"""Manual AMCL initialisation for Gazebo swaps and hardware localisation previews."""
from __future__ import annotations

import itertools
import json
import math
import select
import sys
import time
from collections import deque
from dataclasses import dataclass
from functools import lru_cache

from marl_swap import ros2_executor as rx
from marl_swap.geometry import point_segment_distance, segment_to_pixel_squares_distance
from marl_swap.real_maps import MAP_FILES, MAPS, REAL_ARENA, map_name_of, official_obstacles, planning_grid
from marl_swap.model import Scenario
from marl_swap.preview import preview_data, publish_preview

# Start gate for preflight and before hardware motion.
MAX_SIGMA = (0.05, 0.05, math.radians(10))
# Hardware execution. Moving inflates the covariance along the direction of travel, so a run stops
# after RUN_STRIKES consecutive AMCL samples over RUN_SIGMA, or one sample over HARD_SIGMA.
RUN_SIGMA = (0.08, 0.08, math.radians(15))
HARD_SIGMA = (0.12, 0.12, math.radians(25))
RUN_STRIKES = 3  # at most the ManualPoses history length
MAX_AMCL_AGE = 2.0
MAX_SCAN_AGE = 0.5
CLOCK_SKEW_S = rx.CLOCK_SKEW_S


def uncertainty_problem(variance, limits=MAX_SIGMA):
    if variance is None or len(variance) != 3:
        return "missing AMCL covariance"
    for axis, v, limit in zip(("x", "y", "yaw"), variance, limits):
        if not math.isfinite(v) or v < 0:
            return f"invalid {axis} AMCL variance"
        if v > limit**2:
            unit, scale = ("deg", 180 / math.pi) if axis == "yaw" else ("cm", 100)
            return (f"high AMCL uncertainty, sigma {axis}={math.sqrt(v)*scale:.2f} {unit} "
                    f"(limit {limit*scale:.2f} {unit})")
    return ""


def age_problem(scan_age, amcl_age):
    for label, age, limit in (("scan", scan_age, MAX_SCAN_AGE), ("AMCL", amcl_age, MAX_AMCL_AGE)):
        if not math.isfinite(age):
            return f"missing or invalid {label} timestamp"
        if age < -CLOCK_SKEW_S:
            return f"future {label} timestamp by {-age:.3f} s (limit {CLOCK_SKEW_S:.3f} s)"
        if age > limit:
            return f"stale {label}, age {age:.3f} s (limit {limit:.3f} s)"
    return ""


def feedback_problem(scan_age, amcl_age, variance):
    return age_problem(scan_age, amcl_age) or uncertainty_problem(variance)


def running_problem(history):
    """Tolerate a brief covariance rise while moving, never a sustained or large one."""
    if not history:
        return "missing AMCL covariance"
    if problem := uncertainty_problem(history[-1][3], HARD_SIGMA):
        return problem
    recent = list(history)[-RUN_STRIKES:]
    problems = [uncertainty_problem(variance, RUN_SIGMA) for *_, variance in recent]
    if len(recent) == RUN_STRIKES and all(problems):
        return f"{problems[-1]} in last {RUN_STRIKES} AMCL samples"
    return ""


def check_pose_window(name, history):
    for _, _, _, variance in reversed(history):
        problem = uncertainty_problem(variance)
        if problem:
            raise ValueError(f"{name}: {problem} in last three AMCL samples")


@dataclass(frozen=True)
class Estimate:
    xy: tuple[float, float] | None
    yaw: float | None
    tf_age: float
    odom_age: float
    amcl_age: float
    variance: tuple[float, float, float] | None
    stable: bool


def checked_cell(grid, name, pose):
    if pose.xy is None or pose.yaw is None or not all(map(math.isfinite, (*pose.xy, pose.yaw))):
        raise ValueError(f"{name}: waiting for map TF")
    for label, age, limit in (("TF", pose.tf_age, rx.TF_STALE_S),
                              ("odom", pose.odom_age, rx.ODOM_STALE_S),
                              ("AMCL", pose.amcl_age, MAX_AMCL_AGE)):
        if not -CLOCK_SKEW_S <= age <= limit:
            raise ValueError(f"{name}: missing or stale {label}")
    if problem := uncertainty_problem(pose.variance):
        raise ValueError(f"{name}: {problem}")
    if not pose.stable:
        raise ValueError(f"{name}: waiting for stationary, stable AMCL and TF")
    return start_cell(grid, name, pose.xy)


@lru_cache(maxsize=2)
def wall_segments(arena):
    return [(p, q) for wall in rx.load_walls(arena) for p, q in zip(wall, wall[1:] + wall[:1])]


def start_cell(grid, name, map_xy):
    xy = grid.from_map(map_xy)
    cell = grid.cell_of(xy)
    if cell not in grid.cells or math.dist(xy, grid.center(cell)) > rx.ARRIVAL_RADIUS_M:
        raise ValueError(f"{name}: outside a valid start (within 6 cm of a free cell centre)")
    # An off-centre point can be in a free cell but too close to turn in place.
    map_name = map_name_of(grid)
    if map_name == "official":
        centre = grid.to_map(grid.center(cell))
        if segment_to_pixel_squares_distance(map_xy, centre, official_obstacles()) < grid.meta.r_wall:
            raise ValueError(f"{name}: insufficient clearance on the official map")
    elif any(point_segment_distance(map_xy, p, q) < rx.ESTOP_M / 2 for p, q in wall_segments(
            REAL_ARENA if map_name == "custom" else rx.ARENA_JSON)):
        raise ValueError(f"{name}: insufficient wall clearance to rotate")
    return cell


def check_clearance(grid, cells, positions):
    for a, b in itertools.combinations(cells, 2):
        if (math.dist(grid.center(cells[a]), grid.center(cells[b])) < grid.meta.min_sep
                or math.dist(positions[a], positions[b]) < grid.meta.min_sep + rx.LOCALISATION_MARGIN_M):
            raise ValueError(f"{a}/{b}: insufficient starting clearance")


def live_scenario(grid, estimates):
    """Only measured poses enter the task. A takes B's cell, B takes C's or A's."""
    names = sorted(estimates)
    if len(names) not in (2, 3):
        raise ValueError("Expected two or three robots")
    cells = {n: checked_cell(grid, n, estimates[n]) for n in names}
    check_clearance(grid, cells, {n: estimates[n].xy for n in names})
    goals = {n: cells[next_name] for n, next_name in zip(names, names[1:] + names[:1])}
    yaw = {n: round(math.degrees(estimates[n].yaw - grid.meta.theta)) for n in names}
    return Scenario(f"manual{len(names)}", "manual", 0, cells, goals, yaw)


class Selection:
    """Each RViz drag goes to exactly one namespace. Ignore extra drags until reselected."""
    def __init__(self, names):
        self.names = tuple(names)
        self.remaining = list(names)
        self.current = self.remaining[0]

    def select(self, name):
        if name not in self.names:
            raise ValueError(f"Unknown robot {name}")
        self.current = name

    def take(self):
        name = self.current
        if name in self.remaining:
            self.remaining.remove(name)
        self.current = self.remaining[0] if self.remaining else None
        return name


def stamp_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def matches_arena(msg, map_name):
    """Check the live trinary occupancy grid against the selected localisation map."""
    import numpy as np
    import yaml
    from marl_swap.grid_builder import _read_map
    from marl_swap.ros_tools import _yaw

    spec = _read_map(MAP_FILES[map_name])
    # The staff YAML uses free_thresh=0.25, so Nav2 publishes gray 205 as
    # free. The planning grid still excludes every non-white pixel.
    yaml_map = yaml.safe_load(MAP_FILES[map_name].read_text())
    pixels = spec["image"][::-1]
    probability = 1.0 - pixels / 255.0
    values = np.where(probability > yaml_map["occupied_thresh"], 100,
                      np.where(probability < yaml_map["free_thresh"], 0, -1))
    info, origin = msg.info, msg.info.origin
    return (msg.header.frame_id == "map" and (info.height, info.width) == pixels.shape
            and math.isclose(info.resolution, spec["resolution"], abs_tol=1e-7)
            and math.dist((origin.position.x, origin.position.y), spec["origin"]) < 1e-6
            and abs(_yaw(origin.orientation) - spec["origin_yaw"]) < 1e-6
            and np.array_equal(msg.data, values.ravel()))


class ManualPoses:
    def __init__(self, io):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import OccupancyGrid
        from rclpy.qos import DurabilityPolicy, QoSProfile
        from std_srvs.srv import Empty

        self.io = io
        self.map_name = map_name_of(io.grid)
        self.map_ok = None
        self.scan_stamp = {}
        if not io.node.get_parameter("use_sim_time").value:
            from sensor_msgs.msg import LaserScan
            from rclpy.qos import qos_profile_sensor_data
            for name, ns in io.robots.items():
                self.scan_stamp[name] = -math.inf
                io.node.create_subscription(LaserScan, f"/{ns}/scan",
                    lambda msg, n=name: self.scan_stamp.__setitem__(n, stamp_s(msg.header.stamp)),
                    qos_profile_sensor_data)
        io.node.create_subscription(OccupancyGrid, "/map", self.check_map,
                                    QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.selection = Selection(io.robots)
        self.seeds, self.publishers, self.updates = {}, {}, {}
        self.history = {n: deque(maxlen=3) for n in io.robots}
        self.enabled = True
        for n, ns in io.robots.items():
            self.publishers[n] = io.node.create_publisher(PoseWithCovarianceStamped, f"/{ns}/initialpose", 1)
            self.updates[n] = io.node.create_client(Empty, f"/{ns}/request_nomotion_update")
            io.node.create_subscription(PoseWithCovarianceStamped, f"/{ns}/amcl_pose",
                                        lambda msg, n=n: self.record(n, msg), 10)
        self.tool = io.node.create_subscription(PoseWithCovarianceStamped, "/swap/initialpose", self.route, 1)
        # A stationary AMCL normally skips scans. Request new estimates without moving.
        self.timer = io.node.create_timer(0.55, self.refresh)

    def check_map(self, msg):
        self.map_ok = matches_arena(msg, self.map_name)
        if not self.map_ok:
            raise RuntimeError(f"Live /map differs from {MAP_FILES[self.map_name]}. No dispatch.")
        print(f"Verified /map against {MAP_FILES[self.map_name]}", flush=True)

    def route(self, msg):
        if not self.enabled:
            return
        n = self.selection.current
        if not n:
            print("No robot selected. Type a robot letter and Enter to correct its pose.", flush=True)
            return
        if msg.header.frame_id != "map" or not self.publishers[n].get_subscription_count():
            print(f"{n}: select frame map and wait for AMCL, then repeat the drag.", flush=True)
            return
        # RViz defaults to 0.5 m position sigma, as wide as an entire doorway here.
        msg.pose.covariance[0] = msg.pose.covariance[7] = 0.07**2
        msg.pose.covariance[35] = math.radians(12)**2
        self.history[n].clear()
        self.seeds[n] = self.io.now()
        self.publishers[n].publish(msg)
        self.selection.take()
        print(f"Sent initial pose to {n}. Next robot: {self.selection.current or 'none'}", flush=True)

    def refresh(self):
        from std_srvs.srv import Empty
        for n in self.seeds:
            client = self.updates[n]
            if client.service_is_ready():
                client.call_async(Empty.Request())

    def record(self, n, msg):
        from marl_swap.ros_tools import _yaw
        stamp = stamp_s(msg.header.stamp)
        window = self.history[n]
        if (msg.header.frame_id != "map" or stamp <= self.seeds.get(n, math.inf)
                or (window and stamp <= window[-1][0])):
            return
        p, c = msg.pose.pose, msg.pose.covariance
        window.append((stamp, (p.position.x, p.position.y), _yaw(p.orientation), (c[0], c[7], c[35])))

    def snapshot(self):
        if not self.map_ok:
            raise ValueError("Waiting for verified /map")
        obs, now = self.io.observe(), self.io.now()
        hardware = getattr(self.io, "hardware_dqn", False)
        for n, stamp in self.scan_stamp.items():
            if not hardware and not -CLOCK_SKEW_S <= now - stamp <= 1.0:
                raise ValueError(f"{n}: missing or stale scan, check host and robot clocks")
        estimates = {}
        for n, o in obs.items():
            h, odom = self.history[n], self.io.odom.get(n)
            if not h or odom is None:
                raise ValueError(f"{n}: waiting for manual initial pose and AMCL feedback")
            stamp, _, _, variance = h[-1]
            if hardware:
                if problem := feedback_problem(now - self.scan_stamp[n], now - stamp, variance):
                    raise ValueError(f"{n}: {problem}")
                check_pose_window(n, h)
            twist = odom.twist.twist
            stable = (len(h) == 3 and stamp - h[0][0] >= 0.6 and o.pose_xy is not None and o.map_yaw is not None
                      and math.hypot(twist.linear.x, twist.linear.y) < rx.SETTLE_LINEAR
                      and abs(twist.angular.z) < rx.SETTLE_ANGULAR
                      and all(math.dist(xy, o.pose_xy) <= 0.03
                              and abs(math.remainder(yaw - o.map_yaw, math.tau)) <= math.radians(6)
                              for _, xy, yaw, _ in h))
            estimates[n] = Estimate(o.pose_xy, o.map_yaw, o.pose_age, now - stamp_s(odom.header.stamp),
                                    now - stamp, variance, stable)
        return live_scenario(self.io.grid, estimates), estimates

    def wait(self, *, confirm=None, dry_run=False, hardware=False):
        """Return a stable snapshot, requiring explicit consent for a planned task."""
        action = "close the dry run without motion" if dry_run else "execute"
        prompt = f"READY. Verify scans and poses in RViz. Press Enter to {action}, or type a robot letter to reset."
        if hardware:
            prompt = ("READY. Verify all poses, scans, paths and clear arena. Type GO then Enter to move, "
                      f"{'/'.join(self.io.robots)} to reset, Ctrl+C to stop.")
        last_status, last_check = None, 0
        confirmed_at = None
        while self.io.rclpy.ok():
            self.io.rclpy.spin_once(self.io.node, timeout_sec=0.05)
            if time.monotonic() - last_check < 0.1:
                continue
            last_check = time.monotonic()
            # Consume input before displaying READY. Nav startup and planning can block stdin.
            key = None
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    raise RuntimeError("Terminal closed before confirmation")
                key = line.strip().upper()
                if key in self.io.robots:
                    confirmed_at = None
                    self.selection.select(key)
                    print(f"Next RViz pose: {key}", flush=True)
                    if confirm is not None:
                        return None, None
            try:
                if self.selection.current:
                    raise ValueError(f"Waiting for RViz pose for {self.selection.current}")
                scenario, estimates = self.snapshot()
                if confirm is None or scenario.starts != confirm.starts:
                    return scenario, estimates  # the caller replans if the cells changed
                if key == ("GO" if hardware else "") and last_status == prompt:
                    confirmed_at = self.io.now() + CLOCK_SKEW_S
                if confirmed_at is not None:
                    if all(h[-1][0] > confirmed_at for h in self.history.values()):
                        return scenario, estimates
                    status = "Waiting for fresh feedback after confirmation"
                else:
                    status = prompt
            except ValueError as error:
                confirmed_at = None
                status = str(error)
            if key is not None and key not in self.io.robots and confirmed_at is None:
                print("Not confirmed. Wait for READY or select a robot by letter.", flush=True)
            if status != last_status:
                if status == prompt:
                    for n, pose in estimates.items():
                        print(f"{n}: map ({pose.xy[0]:.3f}, {pose.xy[1]:.3f}) m, "
                              f"yaw {math.degrees(pose.yaw):.1f} deg, {scenario.starts[n]} -> {scenario.goals[n]}")
                print(status, flush=True)
                last_status = status
        raise RuntimeError("ROS shut down before dispatch")


def prepare_preview(grid, scenario, method):
    """Return a clean live dispatcher and a nominal preview for the selected method."""
    dispatch, info = rx.make_dispatch(grid, scenario, method)
    if method == "cbs_adg":
        if not info["nominal_valid"]:
            raise RuntimeError("Invalid CBS plan. No dispatch.")
        preview = preview_data(grid, scenario, dispatch.paths, method)
        preview["preflight_cbs"] = info
        return dispatch, info, preview

    from marl_swap.env_2d import Env2D

    # Only the detour policy accumulates history while choosing actions.
    rollout = rx.make_dispatch(grid, scenario, method)[0] if method == "rule_detour" else dispatch
    env = Env2D(grid, scenario, use_delays=False)
    paths = {n: [c] for n, c in scenario.starts.items()}
    started = time.perf_counter()
    while not env.done:
        valid = rx.valid_joint_actions(grid, env.states)
        env.step(rollout.choose(env.states, valid))
        for name, state in env.states.items():
            paths[name].append(state.cell)
    elapsed = time.perf_counter() - started
    if env.violations or rx.plan_violation(grid, paths) is not None:
        raise RuntimeError("Invalid online prediction. No dispatch.")
    info["prediction"] = dict(success=env.failure is None, failure=env.failure, ticks=env.t,
                              rollout_ms=round(1000 * elapsed, 3), use_delays=False)
    preview = preview_data(grid, scenario, paths, method)
    preview.update(info)
    return dispatch, info, preview


def run_manual(names, method, out, start_nav, *, sensor_only=False, dry_run=False, real_names=None,
               map_name="sim", hardware_dqn=False):
    """Gazebo still supplies safety/benchmark truth. Never use it for the swap plan."""
    if hardware_dqn:
        if dry_run or method != "dqn" or not real_names or len(names) not in (2, 3) or map_name not in MAPS:
            raise ValueError("Hardware motion requires a DQN swap of two or three robots on a supported map")
        sensor_only = True
    elif map_name != "sim" and not dry_run:
        raise ValueError("REAL maps support localisation and preview only")
    grid = planning_grid(map_name)
    sensor_only = sensor_only or dry_run
    if hardware_dqn:
        from marl_swap.real_dqn import HardwareIO
        io = HardwareIO(grid, names, real_names)
    else:
        io = rx.RosIO(grid, names, sensor_only=sensor_only, dry_run=dry_run,
                      audit_truth=not dry_run, real_names=real_names)
    try:
        poses = ManualPoses(io)
        if hardware_dqn:
            io.check_idle()
            start_nav()
            io.connect(poses)
        print("RViz: use 2D Pose Estimate in order " + " -> ".join(names) +
              ". To correct a pose, type its letter and Enter here, then drag again.", flush=True)
        scenario, _ = poses.wait()
        if not dry_run:
            if not hardware_dqn:
                start_nav()
            io.wait_ready()
            scenario, _ = poses.wait()
        while True:
            print("Measured start cells:", scenario.starts, "Targets:", scenario.goals, flush=True)
            dispatch, info, preview = prepare_preview(grid, scenario, method)
            preview.update(dry_run=dry_run, map_verified=True, map_name=map_name,
                           platform="real" if real_names is not None else "gazebo", namespaces=real_names)
            if preview["reference_only"]:
                pred = preview["prediction"]
                status = "goal reached" if pred["success"] else "WARNING: " + pred["failure"]
                print(f'{method} 2D prediction: {status} after {pred["ticks"]} steps. '
                      'Live actions are chosen online and may differ.', flush=True)
            publish_preview(io, preview)
            (out / "preview.json").write_text(json.dumps(preview, indent=2))
            print(f"{method} preview: {out / 'preview.json'}", flush=True)
            if hardware_dqn and not preview["prediction"]["success"]:
                raise RuntimeError("DQN prediction failed. No motion.")
            planned = scenario
            scenario, measured = poses.wait(confirm=planned, dry_run=dry_run, hardware=hardware_dqn)
            if scenario is not None and scenario.starts == planned.starts:
                break
            publish_preview(io, None)
            if scenario is None:
                scenario, _ = poses.wait()
            print("Replanning before confirmation.", flush=True)
        (out / "live_scenario.json").write_text(json.dumps({"map_name": map_name, "scenario": scenario.to_dict()}, indent=2))
        poses.enabled = False
        if not hardware_dqn:
            poses.timer.cancel()
        if dry_run:
            publish_preview(io, None)
            print("Dry run complete. Navigation was not started. No motion commands sent.", flush=True)
            return 0
        log = rx.EventLog()
        log.meta.update(method=method, scenario=scenario.id, platform="real" if hardware_dqn else "gazebo", variant="no_delay",
                        manual_localisation=True, sensor_only=sensor_only, map_sha256=grid.meta.map_sha256, spec_version=rx.SPEC_VERSION,
                        git_commit=rx._git_commit(), t_step_s=rx.T_STEP_S, starts=scenario.starts, goals=scenario.goals,
                        initial_tf={n: [*p.xy, p.yaw] for n, p in measured.items()})
        controller = rx.Controller(grid, scenario, dispatch, use_delays=False, log=log, sensor_only=sensor_only,
                                   walls={"official": [], "custom": rx.load_walls(REAL_ARENA)}.get(map_name))
        if hardware_dqn:
            from marl_swap.real_dqn import EPISODE_LIMIT_S
            log.meta.update(namespaces=real_names, map_name=map_name)
            controller.episode_limit_s = EPISODE_LIMIT_S
            dispatch.strict_barrier = True
            from marl_swap.recording import Waypoints
            report = Waypoints(out, controller, real_names)
            try:
                io.run(controller, report)
            finally:
                report.close(controller)
        else:
            io.run(controller)
        result = rx.write_result(log, info, controller, out / "result.json")
        publish_preview(io, None)
        return result
    finally:
        io.close()
