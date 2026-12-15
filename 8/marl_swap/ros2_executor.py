"""ROS 2 executor: drives the scenario’s Nav2 robots through ExecutorCore (SPEC §6, PLAN step 6).

    python3 -m marl_swap.ros2_executor spawn-file --scenario marl_swap/data/scenario_h.json \
        --out /tmp/robots.yaml                    # spawn poses for make sim/localise ROBOTS=...
    python3 -m marl_swap.ros2_executor run --scenario marl_swap/data/scenario_h.json \
        --method cbs_adg|follow|rule|rule_detour|dqn [--no-delays] --out results/challenge2/gazebo/<run>.json

`--scenario` takes scenario_h.json or a subset file with `--id`. Methods: cbs_adg (CBS plan
dispatched through the ADG), follow (fixed requests: each idle robot asks for its next
planned move on its own, the executor alone keeps them apart; SPEC §3.3 executor test),
dqn (DQN + VDN), rule (the online rule policy), rule_detour (opt-in recovery from repeated joint cells).

The Controller makes every decision from plain observations and is tested offline with a
kinematic stand-in (tests/test_ros2_executor.py); RosIO only moves data between ROS and
the Controller, and imports rclpy itself so that the offline package imports without ROS.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path

from marl_swap.adg import Adg, plan_moves
from marl_swap.baselines import CbsPlanner, Exhausted, OnlinePolicy, RulePolicy
from marl_swap.eventlog import EventLog
from marl_swap.executor_core import ExecutorCore
from marl_swap.geometry import segment_segment_distance
from marl_swap.grid_builder import DEFAULT_OUT, LAB8, ArenaGrid
from marl_swap.model import Action, Cell, DelayEvent, Move, RobotState, Scenario, Status
from marl_swap.runner import SPEC_VERSION, _git_commit, _nominal
from marl_swap.validity import plan_violation, valid_joint_actions

ROBOTS = {"A": "tb_lab8_a", "B": "tb_lab8_b", "C": "tb_lab8_c"}
METHODS = ("cbs_adg", "follow", "rule", "rule_detour", "dqn")
ARENA_JSON = LAB8 / "maps" / "sim_arena" / "arena_real.json"   # SIM; hardware: real_maps.REAL_ARENA
LOOP_HZ = 20.0
T_STEP_S = 4.3                     # SPEC §6.5, G6 calibration
TF_STALE_S, ODOM_STALE_S = 1.0, 0.5
CLOCK_SKEW_S = 0.11  # Gazebo /clock can lag stamped feedback by one 10 Hz tick.
STARTUP_GRACE_S = 5.0
ARRIVAL_RADIUS_M = 0.06            # SPEC §6.3 item 2
ESTOP_M = 0.3048                   # two controller circumcircles touching
LOCALISATION_MARGIN_M = 0.04       # added to min_sep against measured poses (G6: AMCL error median 2.3 cm)
SETTLE_LINEAR, SETTLE_ANGULAR, SETTLE_S = 0.01, 0.05, 1.0
DELAY_PERCENT_RANGE = (2.0, 20.0)
DEFAULT_DELAY_PROGRESS = 0.5       # as env_2d
MAX_SPEED_MPS = 0.15               # nav_tuning_swap.yaml max_speed_mps
NAV_RETRIES = 1                    # resend an edge once, then stop (SPEC §6.3 item 2)
REQUEST_RETRY_S = 0.5
TICK_TIMEOUT_S = 1.5 * T_STEP_S       # online tick barrier: longest wait for a moving robot
DEFAULT_MODEL = Path(__file__).parent / "data" / "dqn_vdn_seed0.npz"
EPISODE_LIMIT_S = 120 * T_STEP_S
NO_PROGRESS_S = 60.0
CM_SLOWDOWN_MPS = 0.005
TRACE_PERIOD_S = 0.2
# Per-robot trace columns. Truth exists only in Gazebo; amcl_* is the map->base_footprint TF.
TRACE_FIELDS = ("true_x", "true_y", "true_yaw", "amcl_x", "amcl_y", "amcl_yaw",
                "sigma_x", "sigma_y", "sigma_yaw", "cmd_v", "cmd_w")
TRACE_UNITS = {"t": "s", "x/y/sigma_x/sigma_y": "m", "yaw/sigma_yaw": "rad", "cmd_v": "m/s", "cmd_w": "rad/s"}
BODY = ((0.038, 0.089), (0.038, -0.089), (-0.102, -0.089), (-0.102, 0.089))   # SPEC §2.4


def goal_checker(grid: ArenaGrid, cell: Cell) -> str:
    return "f1_goal_checker" if cell[1] == 5 and cell in grid.rooms.get("F1", ()) else "goal_checker"


def nav_waypoint(grid: ArenaGrid, cell: Cell) -> tuple[float, float]:
    """FollowPath waypoint in map coordinates; arrivals still use the original centre."""
    x, y = grid.center(cell)
    if goal_checker(grid, cell) == "f1_goal_checker":
        # F1 north wall: 17.5 cm from row 5. Move the approach and turn
        # together, leaving 2 cm Nav2 tolerance inside the 6 cm arrival radius.
        y -= 0.04
    return grid.to_map((x, y))


def delay_percent(progress: float, delta_k: int, cell_m: float = 0.15) -> float:
    """Speed limit that spreads the rest of the edge over delta_k x T_step, so the robot
    stays on the edge about as long as in the 2D model (SPEC §6.5), within 2-20 %."""
    speed = (1.0 - progress) * cell_m / (delta_k * T_STEP_S)
    low, high = DELAY_PERCENT_RANGE
    return round(min(high, max(low, 100.0 * speed / MAX_SPEED_MPS)), 2)


# ------------------------------------------------------------------ geometry
def body_outline(xy: tuple[float, float], yaw: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [(xy[0] + c * x - s * y, xy[1] + s * x + c * y) for x, y in BODY]


def _inside(p, polygon) -> bool:
    inside = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y0 > p[1]) != (y1 > p[1]) and p[0] < x0 + (p[1] - y0) * (x1 - x0) / (y1 - y0):
            inside = not inside
    return inside


def polygon_distance(a: list, b: list) -> float:
    """Distance between two convex polygons; 0 when they touch or overlap."""
    if _inside(a[0], b) or _inside(b[0], a):
        return 0.0
    edges_a, edges_b = list(zip(a, a[1:] + a[:1])), list(zip(b, b[1:] + b[:1]))
    return min(segment_segment_distance(p, q, r, s) for (p, q), (r, s) in itertools.product(edges_a, edges_b))


def load_walls(path: Path = ARENA_JSON) -> list[list[tuple[float, float]]]:
    """Wall rectangles in the map frame (arena = world = map, SPEC §2.1)."""
    walls = []
    for wall in json.loads(path.read_text())["walls"]:
        x0, y0, x1, y1 = wall["bounds_m"]
        walls.append([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return walls


# ------------------------------------------------------------------ interfaces
@dataclass
class Observation:
    """One robot at one loop step. Poses are in the map frame."""
    pose_xy: tuple[float, float] | None      # AMCL / TF: what the controller uses
    pose_age: float                          # seconds since the TF stamp
    odom_age: float                          # seconds since the last odom message
    truth_xy: tuple[float, float] | None = None   # ground truth: evaluation only
    truth_yaw: float = 0.0
    linear: float = 0.0
    angular: float = 0.0
    nav: str | None = None                   # result of the latest FollowPath goal, reported once
    cm_active: bool = False                  # collision monitor output below its input
    map_yaw: float | None = None
    amcl_sigma: tuple[float, float, float] | None = None   # AMCL x, y, yaw standard deviations
    cmd: tuple[float, float] | None = None   # last linear, angular velocity sent on cmd_vel


@dataclass(frozen=True)
class Command:
    kind: str                                # "follow", "speed_limit", "cancel_all"
    robot: str | None = None
    move: Move | None = None
    percent: float | None = None


class AdgDispatch:
    """CBS + ADG: submit the ADG's dispatchable moves of idle robots as one batch."""

    method = "cbs_adg"

    def __init__(self, grid: ArenaGrid, paths: dict[str, list[Cell]]):
        self.paths = paths
        self.adg = Adg.from_paths(grid, paths)
        self.done, self.running, self.pending, self.held = set(), {}, {}, set()

    def requests(self, ctrl: Controller) -> list[dict[str, Move]]:
        free = {n for n, s in ctrl.core.robots.items() if s.status is Status.IDLE and n not in self.running}
        self.pending = {n.robot: n for n in self.adg.dispatchable(self.done, free)}
        for robot in sorted(free - set(self.pending)):          # log each ADG hold once
            node = next((n for n in self.adg.by_robot.get(robot, ()) if n not in self.done), None)
            if node is not None and node not in self.held:
                self.held.add(node)
                waiting = sorted({p.robot for p in self.adg.predecessors[node] - self.done} - {robot})
                ctrl.log.add(round(ctrl.elapsed, 3), "defer", robot, by="adg", leaders=waiting,
                             source=list(node.move.source), target=list(node.move.target))
        return [{r: n.move for r, n in self.pending.items()}] if self.pending else []

    def submitted(self, ctrl: Controller, batch: dict[str, Move], accepted: bool, reason: str | None) -> None:
        if accepted:
            self.running.update(self.pending)
        else:
            ctrl.log.add(ctrl.elapsed, "adg_mismatch", None, reason=reason)

    def last_move(self, name: str) -> bool:
        node = self.running.get(name)
        return node is not None and node.index == len(self.adg.by_robot[name]) - 1

    def arrived(self, name: str) -> None:
        self.done.add(self.running.pop(name))


class FollowDispatch:
    """Fixed requests (SPEC §3.3): each idle robot asks on its own for its next planned move,
    not before the plan's timetable (planned start step x pace_s, as the 2D reference keeps
    the planned step) and again every REQUEST_RETRY_S while the executor blocks it."""

    method = "follow"

    def __init__(self, grid: ArenaGrid, paths: dict[str, list[Cell]], pace_s: float = T_STEP_S,
                 gates: dict | None = None):
        self.gates = gates or {}                 # (robot, move index) -> condition(ctrl, self)
        self.nodes = plan_moves(paths)
        self.moves = {n: [node.move for node in nodes] for n, nodes in self.nodes.items()}
        self.next = {n: 0 for n in self.moves}
        self.retry_at = {n: 0.0 for n in self.moves}
        self.pace_s = pace_s

    def requests(self, ctrl: Controller) -> list[dict[str, Move]]:
        out = []
        for name in sorted(self.moves):
            state, k = ctrl.core.robots[name], self.next[name]
            if (state.status is Status.IDLE and k < len(self.moves[name])
                    and ctrl.elapsed >= max(self.retry_at[name], (self.nodes[name][k].step - 1) * self.pace_s)
                    and self.gates.get((name, k), lambda c, d: True)(ctrl, self)):
                out.append({name: self.moves[name][k]})
        return out

    def submitted(self, ctrl: Controller, batch: dict[str, Move], accepted: bool, reason: str | None) -> None:
        (name,) = batch
        if accepted:
            self.next[name] += 1
        else:
            self.retry_at[name] = ctrl.elapsed + REQUEST_RETRY_S

    def last_move(self, name: str) -> bool:
        return self.next[name] == len(self.moves[name])

    def arrived(self, name: str) -> None:
        pass


class OnlineDispatch:
    """An online policy (rule, DQN) choosing a joint action from A_valid at tick barriers,
    as the 2D env's fixed-tick MDP (SPEC §5.3): after a decision, the next one waits until
    every robot that was moving has arrived, or TICK_TIMEOUT_S has passed (a robot slowed
    by a delay stays in transit across ticks, as in 2D). An all-wait decision with nobody
    moving is reconsidered after one T_step. wait_i counts the decisions at which an idle
    robot waited (the 2D env counts idle ticks)."""

    def __init__(self, grid: ArenaGrid, policy: OnlinePolicy, method: str):
        self.grid, self.policy, self.method = grid, policy, method
        self.retry_at, self.decision_ms, self.shielded = 0.0, [], 0
        self.strict_barrier = False
        self.pending: set[str] = set()       # robots moving at the last decision
        self.decided_at = -math.inf

    def _barrier(self, ctrl: Controller) -> bool:
        """True while the last tick has not ended."""
        states = ctrl.core.robots
        self.pending = {n for n in self.pending if states[n].status in (Status.IN_TRANSIT, Status.DEFERRED)}
        return bool(self.pending) and (self.strict_barrier or ctrl.elapsed - self.decided_at < TICK_TIMEOUT_S)

    def requests(self, ctrl: Controller) -> list[dict[str, Move]]:
        states = ctrl.core.robots
        if ctrl.elapsed < self.retry_at or self._barrier(ctrl) \
                or not any(s.status is Status.IDLE for s in states.values()):
            return []
        valid = valid_joint_actions(self.grid, states, sweep_sep=ctrl.core.measured_sep)
        started = time.perf_counter()
        joint = self.choose(states, valid)
        self.decision_ms.append((time.perf_counter() - started) * 1000)
        preferred = getattr(self.policy, "preferred_unmasked", None)
        if preferred is not None and preferred(self.grid, states) not in valid:
            self.shielded += 1
        batch = {n: Move(s.cell, joint[n].apply(s.cell)) for n, s in states.items()
                 if s.status is Status.IDLE and joint[n] is not Action.WAIT}
        for name, state in states.items():
            if state.status is Status.IDLE and joint[name] is Action.WAIT:
                state.wait_steps += 1
        self.decided_at = ctrl.elapsed
        self.pending = {n for n, s in states.items() if s.status in (Status.IN_TRANSIT, Status.DEFERRED)} | set(batch)
        if not self.pending:
            self.retry_at = ctrl.elapsed + T_STEP_S
        return [batch] if batch else []

    def choose(self, states, valid):
        return self.policy.decide(self.grid, states, valid)

    def submitted(self, ctrl: Controller, batch, accepted: bool, reason: str | None) -> None:
        if not accepted:
            raise RuntimeError(f"online policy chose outside A_valid: {reason}")

    def last_move(self, name: str) -> bool:
        return False

    def arrived(self, name: str) -> None:
        pass


class DetourDispatch(OnlineDispatch):
    """On a repeated stationary configuration, look for a short way out of the cycle."""

    def __init__(self, grid: ArenaGrid):
        super().__init__(grid, RulePolicy(), "rule_detour")
        self.visited = set()
        self.route = deque()
        self.detours = 0

    def _barrier(self, ctrl):
        waiting = super()._barrier(ctrl)
        # A detour is a sequence of joint steps. Finish each before starting the next.
        return waiting or bool(self.route and self.pending)

    def choose(self, states, valid):
        if all(r.status is Status.IDLE for r in states.values()):
            cells = tuple(r.cell for r in states.values())
            if not self.route and cells in self.visited and any(r.cell != r.goal for r in states.values()):
                self.route.extend(self._escape(states, cells))
                if self.route:
                    self.detours += 1
            self.visited.add(cells)
            if self.route and self.route[0] in valid:
                return self.route.popleft()
        self.route.clear()
        return super().choose(states, valid)

    def _escape(self, states, root):
        """Breadth-first search until total goal distance decreases. Keep home robots still."""
        def cost(cells):
            return sum(self.grid.dist(c, r.goal) for c, r in zip(cells, states.values()))

        initial = cost(root)
        queue, seen = deque([(root, [])]), {root}
        while queue:
            cells, path = queue.popleft()
            current = {n: replace(r, cell=c, status=Status.PARKED if c == r.goal else Status.IDLE)
                       for (n, r), c in zip(states.items(), cells)}
            for step in valid_joint_actions(self.grid, current):
                nxt = tuple(step[n].apply(r.cell) for n, r in current.items())
                if nxt in seen:
                    continue
                if cost(nxt) < initial:
                    return path + [step]
                seen.add(nxt)
                if len(seen) >= 500:  # local recovery only, bound work in the ROS control loop
                    return []
                queue.append((nxt, path + [step]))
        return []


@dataclass
class _Delay:
    event: DelayEvent
    on_at: float | None = None
    off_at: float | None = None


@dataclass
class _Robot:
    move_started: float = 0.0
    resends: int = 0
    arrival: float | None = None          # time of the final arrival at the goal
    moves: int = 0
    cm_since: float | None = None
    cm_count: int = 0
    cm_seconds: float = 0.0
    in_contact: bool = False


# ------------------------------------------------------------------ controller
class Controller:
    """All execution decisions (SPEC §6.3-§6.6). step() takes observations, returns commands."""

    def __init__(self, grid: ArenaGrid, scenario: Scenario, dispatch, use_delays: bool = True,
                 walls: list | None = None, log: EventLog | None = None, *, sensor_only=False):
        self.sensor_only = sensor_only
        self.min_estimated_sep = math.inf
        self.truth_goals_ok = None
        self.audit_complete = True
        self.grid, self.scenario, self.dispatch = grid, scenario, dispatch
        self.walls = load_walls() if walls is None else walls
        self.log = log or EventLog()
        self.t0: float | None = None
        self.elapsed = 0.0
        robots = {n: RobotState(n, tuple(scenario.starts[n]), tuple(scenario.goals[n]),
                                pose_xy=grid.center(scenario.starts[n])) for n in scenario.starts}
        self.core = ExecutorCore(grid, robots, self.log, clock=lambda: round(self.elapsed, 3),
                                 margin_m=LOCALISATION_MARGIN_M)
        self.delays = [_Delay(d) for d in scenario.delays] if use_delays else []
        self.robot = {n: _Robot() for n in scenario.starts}
        for n in self.robot:                     # already home: arrived at t = 0, as in 2D
            if tuple(scenario.starts[n]) == tuple(scenario.goals[n]):
                self.robot[n].arrival = 0.0
        self.episode_limit_s = EPISODE_LIMIT_S
        self.done, self.failure = False, None
        self.min_sep_m, self.min_wall_m = math.inf, math.inf
        self.violations, self.contacts, self.estops = 0, 0, 0
        self._violating: set = set()
        self._settled_since: float | None = None
        self._last_progress, self._signature = 0.0, None
        self.trace: list[list] = []          # every TRACE_PERIOD_S: t, then TRACE_FIELDS per robot
        self._traced_at = -math.inf
        self._pending_nav: dict[str, str] = {}

    # -------------------------------------------------------------- the loop
    def step(self, now: float, obs: dict[str, Observation], *, audit=None) -> list[Command]:
        if self.done:
            return []
        if self.t0 is None:
            self.t0 = now
        self.elapsed = now - self.t0
        commands: list[Command] = []
        # Optional simulator guard. No truth samples are needed for sensor-mode decisions.
        truth = (audit or {}) if self.sensor_only else obs
        self.audit_complete &= all(n in truth and truth[n].truth_xy is not None for n in self.robot)
        if self._monitor(truth):
            return self._estop(f"Gazebo centre distance below {ESTOP_M} m")
        if self.sensor_only and set(obs) != set(self.robot):
            return self._estop("missing robot feedback")
        stale = [n for n, o in obs.items() if not feedback_ok(o, self.sensor_only)]
        if stale and (self.sensor_only or self.elapsed > STARTUP_GRACE_S):
            o = obs[stale[0]]
            return self._estop(f"stale feedback from {stale[0]}: tf {o.pose_age:.2f} s, odom {o.odom_age:.2f} s")
        if stale:
            # RosIO reports each action result once. Keep it through the startup
            # grace period, then confirm against fresh TF before releasing any edge.
            self._pending_nav.update({n: o.nav for n, o in obs.items() if o.nav is not None})
            return []
        if self.sensor_only:
            for a, b in itertools.combinations(obs, 2):
                distance = math.dist(obs[a].pose_xy, obs[b].pose_xy)
                self.min_estimated_sep = min(self.min_estimated_sep, distance)
                if distance < ESTOP_M + LOCALISATION_MARGIN_M:
                    return self._estop(f"estimated separation {a}/{b}: {distance:.4f} m")
        if self.elapsed - self._traced_at >= TRACE_PERIOD_S:
            self._traced_at = self.elapsed
            row = [round(self.elapsed, 2)]
            for n in self.robot:
                t = truth.get(n)
                o = obs[n]
                row += ([round(v, 4) for v in (*t.truth_xy, t.truth_yaw)] if t and t.truth_xy else [None] * 3)
                row += [round(v, 4) for v in o.pose_xy]
                row.append(None if o.map_yaw is None else round(o.map_yaw, 4))
                row += [round(v, 4) for v in o.amcl_sigma] if o.amcl_sigma else [None] * 3
                row += [round(v, 4) for v in o.cmd] if o.cmd else [None] * 2
            self.trace.append(row)
        for name, o in obs.items():
            self.core.update_pose(name, self.grid.from_map(o.pose_xy), now)
            self._collision_monitor(name, o.cm_active)
        commands += self._delays()
        for name, o in obs.items():
            if name in self._pending_nav:
                o = replace(o, nav=self._pending_nav.pop(name))
            commands += self._nav_result(name, o)
            if self.done:
                return commands
        for name in self.core.releasable():
            commands.append(self._follow(name, self.core.start(name)))
        for batch in self.dispatch.requests(self):
            result = self.core.submit(batch)
            self.dispatch.submitted(self, batch, result.accepted, result.reason)
            if result.accepted:
                commands += [self._follow(n, batch[n]) for n in result.start_now]
        self._finish(obs)
        if self.sensor_only and self.done and all(n in truth and truth[n].truth_xy for n in self.robot):
            self.truth_goals_ok = all(self.grid.cell_of(self.grid.from_map(truth[n].truth_xy)) == goal
                                      for n, goal in self.scenario.goals.items())
        return commands

    def _follow(self, name: str, move: Move) -> Command:
        r = self.robot[name]
        r.move_started, r.resends = self.elapsed, 0
        return Command("follow", name, move)

    # -------------------------------------------------------------- arrivals
    def _nav_result(self, name: str, o: Observation) -> list[Command]:
        state = self.core.robots[name]
        if o.nav is None or state.status is not Status.IN_TRANSIT:
            return []
        move, r = state.committed, self.robot[name]
        target = self.grid.to_map(self.grid.center(move.target))
        here = self.grid.from_map(o.pose_xy)
        confirmed = (o.nav == "succeeded" and math.dist(o.pose_xy, target) <= ARRIVAL_RADIUS_M
                     and self.grid.cell_of(here) == move.target)
        if confirmed:
            last = self.dispatch.last_move(name)
            self.core.mark_arrived(name, parked=last)
            self.dispatch.arrived(name)
            r.moves += 1
            r.arrival = self.elapsed if move.target == state.goal else None
            return []
        if r.resends < NAV_RETRIES:
            r.resends += 1
            return [Command("follow", name, move)]
        detail = (f"{name} not confirmed at {move.target}: {math.dist(o.pose_xy, target):.3f} m"
                  if o.nav == "succeeded" else f"{name} FollowPath {o.nav} on {move}")
        return self._estop(detail)

    # -------------------------------------------------------------- delays
    def _delays(self) -> list[Command]:
        commands = []
        for d in self.delays:
            name = d.event.robot
            state = self.core.robots[name]
            if d.on_at is None:
                if state.status is not Status.IN_TRANSIT:
                    continue
                edge = (state.committed.source, state.committed.target)
                if d.event.edge is not None and edge != tuple(d.event.edge):
                    continue
                if d.event.edge is None and self.robot[name].move_started < d.event.trigger_step * T_STEP_S:
                    continue
                at = d.event.progress if d.event.progress is not None else DEFAULT_DELAY_PROGRESS
                if state.progress < at:
                    continue
                d.on_at = self.elapsed
                percent = delay_percent(state.progress, d.event.delta_k, self.grid.meta.cell_m)
                self.log.add(round(self.elapsed, 3), "delay_on", name, delta_k=d.event.delta_k,
                             progress=round(state.progress, 3), edge=[list(edge[0]), list(edge[1])],
                             percent=percent)
                commands.append(Command("speed_limit", name, percent=percent))
            elif d.off_at is None and self.elapsed - d.on_at >= d.event.delta_k * T_STEP_S:
                d.off_at = self.elapsed
                self.log.add(round(self.elapsed, 3), "delay_off", name,
                             seconds=round(d.off_at - d.on_at, 3))
                commands.append(Command("speed_limit", name, percent=0.0))
        return commands

    # -------------------------------------------------------------- monitoring
    def _monitor(self, obs: dict[str, Observation]) -> bool:
        """Ground-truth separation, contact and wall distance; True means emergency stop."""
        truth = {n: o for n, o in obs.items() if o.truth_xy is not None}
        outlines = {n: body_outline(o.truth_xy, o.truth_yaw) for n, o in truth.items()}
        stop = False
        for a, b in itertools.combinations(sorted(truth), 2):
            d = math.dist(truth[a].truth_xy, truth[b].truth_xy)
            self.min_sep_m = min(self.min_sep_m, d)
            if d < self.grid.meta.min_sep - 1e-9:
                if (a, b) not in self._violating:
                    self._violating.add((a, b))
                    self.violations += 1
                    self.log.add(round(self.elapsed, 3), "violation", a, other=b, distance_m=round(d, 4))
            else:
                self._violating.discard((a, b))
            stop |= d < ESTOP_M
        for name, outline in outlines.items():
            near = [w for w in self.walls
                    if math.dist(truth[name].truth_xy, ((w[0][0] + w[2][0]) / 2, (w[0][1] + w[2][1]) / 2)) < 0.6]
            wall = min((polygon_distance(outline, w) for w in near), default=math.inf)
            robots = min((polygon_distance(outline, outlines[m]) for m in outlines if m != name), default=math.inf)
            self.min_wall_m = min(self.min_wall_m, wall)
            touching, r = min(wall, robots) <= 0.0, self.robot[name]
            if touching and not r.in_contact:
                self.contacts += 1
                self.log.add(round(self.elapsed, 3), "violation", name, contact="wall" if wall <= 0 else "robot")
            r.in_contact = touching
        return stop

    def _collision_monitor(self, name: str, active: bool) -> None:
        r = self.robot[name]
        if active and r.cm_since is None:
            r.cm_since, r.cm_count = self.elapsed, r.cm_count + 1
            self.log.add(round(self.elapsed, 3), "cm_intervention", name, state="on")
        elif not active and r.cm_since is not None:
            r.cm_seconds += self.elapsed - r.cm_since
            self.log.add(round(self.elapsed, 3), "cm_intervention", name, state="off",
                         seconds=round(self.elapsed - r.cm_since, 3))
            r.cm_since = None

    # -------------------------------------------------------------- the end
    def _estop(self, reason: str) -> list[Command]:
        self.estops += 1
        self.done, self.failure = True, "estop"
        self.log.add(round(self.elapsed, 3), "estop", None, reason=reason)
        return [Command("cancel_all")]

    def _finish(self, obs: dict[str, Observation]) -> None:
        states = self.core.robots
        signature = tuple((s.cell, s.status, round(s.progress, 2)) for s in states.values())
        if signature != self._signature:
            self._signature, self._last_progress = signature, self.elapsed
        home = all(s.cell == s.goal and s.status in (Status.IDLE, Status.PARKED) for s in states.values())
        still = all(abs(o.linear) < SETTLE_LINEAR and abs(o.angular) < SETTLE_ANGULAR for o in obs.values())
        if home and still:
            if self._settled_since is None:
                self._settled_since = self.elapsed
            if self.elapsed - self._settled_since >= SETTLE_S:
                self.done = True
                if self.sensor_only:
                    for n, o in obs.items():
                        xy = self.grid.from_map(o.pose_xy)
                        goal = states[n].goal
                        if self.grid.cell_of(xy) != goal or math.dist(xy, self.grid.center(goal)) > ARRIVAL_RADIUS_M:
                            self.failure = "goal_mismatch"
                            break
                elif self.violations or self.contacts:
                    self.failure = "safety_violation"
                # Evaluation only, after settling. Never steer using Gazebo truth.
                elif any(o.truth_xy is None or self.grid.cell_of(self.grid.from_map(o.truth_xy)) != states[n].goal
                         for n, o in obs.items()):
                    self.failure = "goal_mismatch"
            return
        self._settled_since = None
        if self.elapsed - self._last_progress >= NO_PROGRESS_S:
            self.done, self.failure = True, "no_progress"
            self.log.add(round(self.elapsed, 3), "no_progress", None, seconds=NO_PROGRESS_S)
        elif self.elapsed >= self.episode_limit_s:
            self.done, self.failure = True, "timeout"
            self.log.add(round(self.elapsed, 3), "timeout", None, seconds=self.episode_limit_s)

    def metrics(self) -> dict:
        success = self.done and self.failure is None
        arrivals = {n: r.arrival for n, r in self.robot.items()}
        for r in self.robot.values():                    # close an open intervention
            if r.cm_since is not None:
                r.cm_seconds += self.elapsed - r.cm_since
                r.cm_since = None
        out = {
            "success": success, "failure": self.failure, "completion_s": round(self.elapsed, 3),
            "makespan_exec_s": round(max(arrivals.values()), 3) if success else None,
            "soc_exec_s": round(sum(arrivals.values()), 3) if success else None,
            "moves": {n: r.moves for n, r in self.robot.items()},
            "min_sep_m": round(self.min_sep_m, 4) if self.min_sep_m < math.inf else None,
            "min_wall_m": round(self.min_wall_m, 4) if self.min_wall_m < math.inf else None,
            "violations": self.violations, "contacts": self.contacts, "estops": self.estops,
            "blocks": len(self.log.of_type("block")),
            "delays_fired": sum(d.on_at is not None for d in self.delays),
            "cm_interventions": {n: {"count": r.cm_count, "seconds": round(r.cm_seconds, 3)}
                                 for n, r in self.robot.items()},
        }
        if self.sensor_only:
            out.update(min_estimated_sep_m=round(self.min_estimated_sep, 4)
                       if math.isfinite(self.min_estimated_sep) else None,
                       truth_goals_ok=self.truth_goals_ok, truth_audit_complete=self.audit_complete)
            if not self.audit_complete:
                out.update(contacts=None, violations=None, min_sep_m=None, min_wall_m=None)
        if isinstance(self.dispatch, DetourDispatch):
            out["detours"] = self.dispatch.detours
        if isinstance(self.dispatch, OnlineDispatch) and self.dispatch.decision_ms:
            ms = sorted(self.dispatch.decision_ms)
            out.update(decision_ms_mean=round(sum(ms) / len(ms), 4),
                       decision_ms_p99=round(ms[int(0.99 * (len(ms) - 1))], 4),
                       shield_interventions=self.dispatch.shielded)
        return out


# ------------------------------------------------------------------ scenarios
def load_scenario(path: Path, scenario_id: str | None = None) -> tuple[Scenario, dict | None]:
    """A scenario and its reference (scenario H: paths, the blocked move of B) from a frozen data file."""
    data = json.loads(Path(path).read_text())
    if "scenario" in data:
        ref = data.get("reference")
        if ref:
            ref = {"paths": {n: [tuple(c) for c in p] for n, p in ref["paths"].items()},
                   "blocked": Move(*(tuple(c) for c in ref["b_blocked"][0]["move"])) if ref.get("b_blocked") else None}
        return Scenario.from_dict(data["scenario"]), ref
    for item in data["scenarios"]:
        if item["id"] == scenario_id:
            return Scenario.from_dict(item), None
    raise KeyError(f"{scenario_id} is not in {path}")


def spawn_yaml(grid: ArenaGrid, scenario: Scenario) -> str:
    """Robots file (Lab 8 robots_file format) placing each robot on its start cell."""
    lines = [f"# {scenario.id}: generated by marl_swap.ros2_executor spawn-file"]
    for name in scenario.starts:
        ns = ROBOTS[name]
        x, y = grid.to_map(grid.center(scenario.starts[name]))
        yaw = math.radians(scenario.yaw_deg[name]) + grid.meta.theta
        lines += [f"- robot_name: {ns}   # cell {list(scenario.starts[name])}",
                  f"  x: {x:.4f}", f"  y: {y:.4f}", f"  yaw: {math.remainder(yaw, math.tau):.4f}"]
    return "\n".join(lines) + "\n"


def h_gates(paths: dict[str, list[Cell]], scenario: Scenario, blocked: Move) -> dict:
    """Scenario H executor test (SPEC §3.3), sequenced as the 2D test: A starts its delayed
    door edge only once B waits one move before the move the 2D reference saw blocked, and
    B requests that move only once A's slowdown is on. Each gate also opens once the other
    robot has gone past that point, so neither can deadlock; the executor alone decides
    whether B may go."""
    moves = {n: [node.move for node in nodes] for n, nodes in plan_moves(paths).items()}
    a = moves["A"].index(Move(*scenario.delays[0].edge))
    b = moves["B"].index(blocked)

    before = max(b - 1, 0)              # B steps onto blocked.source as A leaves: wait one move earlier

    def a_may_start(ctrl, d):
        state = ctrl.core.robots["B"]
        return d.next["B"] > before or (d.next["B"] == before and state.status is Status.IDLE
                                        and state.cell == moves["B"][before].source)

    def b_may_request(ctrl, d):
        done = d.next["A"] > a and ctrl.core.robots["A"].status is not Status.IN_TRANSIT
        return done or any(x.on_at is not None for x in ctrl.delays)
    return {("A", a): a_may_start, ("B", b): b_may_request}


def make_dispatch(grid: ArenaGrid, scenario: Scenario, method: str, paths=None, gates: dict | None = None,
                  model: Path | None = None):
    """The dispatcher for a method; CBS plans here (once) unless paths are given."""
    if method == "rule_detour":
        return DetourDispatch(grid), {}
    if method == "rule":
        return OnlineDispatch(grid, RulePolicy(), "rule"), {}
    if method == "dqn":
        from marl_swap.dqn_vdn import DqnPolicy
        return OnlineDispatch(grid, DqnPolicy.load(model or DEFAULT_MODEL), "dqn"), {}
    planner = CbsPlanner(max_expansions=200_000)
    info = {}
    if paths is None:
        paths = planner.plan(grid, scenario.starts, scenario.goals)
        info["max_expansions"] = planner.max_expansions
        info["planning_ms"] = round(planner.last_planning_ms, 2)
    if isinstance(paths, Exhausted) or paths is None:
        raise RuntimeError(f"CBS gave no plan: {paths}")
    info.update(nominal_valid=plan_violation(grid, paths) is None, **_nominal(paths))
    if method == "cbs_adg":
        return AdgDispatch(grid, paths), info
    if method == "follow":
        return FollowDispatch(grid, paths, gates=gates), info
    raise ValueError(method)


# ------------------------------------------------------------------ ROS
_STATUS = {4: "succeeded", 5: "canceled", 6: "aborted"}


def amcl_sigma(variance):
    """Standard deviations from AMCL's x, y, yaw variances; None until AMCL has published."""
    if variance is None or not all(math.isfinite(v) and v >= 0 for v in variance):
        return None
    return tuple(math.sqrt(v) for v in variance)


def feedback_ok(o, sensor_only):
    if o.pose_xy is None or o.pose_age > TF_STALE_S or o.odom_age > ODOM_STALE_S:
        return False
    return not sensor_only or (o.pose_age >= -CLOCK_SKEW_S and o.odom_age >= -CLOCK_SKEW_S
                               and all(map(math.isfinite, (*o.pose_xy, o.linear, o.angular))))


class RosIO:
    """rclpy side: TF, odom, ground truth, collision monitor twists, FollowPath, SpeedLimit."""

    def __init__(self, grid: ArenaGrid, names, *, sensor_only=False, dry_run=False, audit_truth=False, real_names=None):
        if real_names is not None and not dry_run:
            raise ValueError("Hardware supports dry-run only")
        self.sensor_only = sensor_only or dry_run
        self.dry_run = dry_run
        self.robots = {n: (ROBOTS if real_names is None else real_names)[n] for n in names}
        import rclpy
        from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
        from nav2_msgs.action import FollowPath
        from nav2_msgs.msg import SpeedLimit
        from nav_msgs.msg import Odometry
        from rclpy.qos import qos_profile_sensor_data
        from rclpy.action import ActionClient
        from rclpy.parameter import Parameter
        from tf2_ros import Buffer, TransformListener

        self.rclpy, self.FollowPath, self.SpeedLimit = rclpy, FollowPath, SpeedLimit
        rclpy.init(**self.init_options())
        self.grid = grid
        self.node = rclpy.create_node("marl_swap_executor", parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, real_names is None)])
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self.node)
        self.clients, self.limiters = {}, {}
        self.odom_at = {n: None for n in self.robots}
        self.odom = {}
        self.truth = {n: None for n in self.robots}
        self.cm = {n: {"in": 0.0, "out": 0.0, "out_w": 0.0} for n in self.robots}
        self.amcl_var = {n: None for n in self.robots}
        self.goal_seq = {n: 0 for n in self.robots}
        self.handles = {n: None for n in self.robots}
        self.nav = {n: None for n in self.robots}
        self.limit = {n: None for n in self.robots}       # (percent, publish until)
        for name, ns in self.robots.items():
            self.node.create_subscription(Odometry, f"/{ns}/odom",
                                          lambda m, n=name: self._odometry(n, m),
                                          10 if real_names is None else qos_profile_sensor_data)
            self.node.create_subscription(PoseWithCovarianceStamped, f"/{ns}/amcl_pose",
                                          lambda m, n=name: self._amcl(n, m), 10)
            if dry_run:
                continue  # no action handles or control publishers in localisation-only mode
            self.clients[name] = ActionClient(self.node, FollowPath, f"/{ns}/follow_path")
            self.limiters[name] = self.node.create_publisher(SpeedLimit, f"/{ns}/speed_limit", 10)
            if not sensor_only or audit_truth:
                self.node.create_subscription(Odometry, f"/{ns}/ground_truth",
                                              lambda m, n=name: self.truth.__setitem__(n, m), 10)
            self.node.create_subscription(Twist, f"/{ns}/cmd_vel_smoothed",
                                          lambda m, n=name: self.cm[n].__setitem__("in", m.linear.x), 10)
            self.node.create_subscription(Twist, f"/{ns}/cmd_vel",
                                          lambda m, n=name: self.cm[n].update(out=m.linear.x, out_w=m.angular.z), 10)

    def init_options(self):
        return {}

    def _amcl(self, name, message):
        c = message.pose.covariance
        self.amcl_var[name] = (c[0], c[7], c[35])

    def _odometry(self, name, message):
        self.odom[name] = message
        stamp = message.header.stamp
        self.odom_at[name] = stamp.sec + stamp.nanosec * 1e-9 if self.sensor_only else self.now()

    def now(self) -> float:
        return self.node.get_clock().now().nanoseconds / 1e9

    def wait_ready(self, timeout: float = 60.0, *, warmup_s=0.0) -> None:
        fresh_since = None
        deadline = time.monotonic() + timeout
        for name, client in self.clients.items():
            if not client.wait_for_server(timeout_sec=max(1.0, deadline - time.monotonic())):
                raise RuntimeError(f"/{ROBOTS[name]}/follow_path is not available; start make nav first")
        while time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            obs = self.observe()
            if not obs or not all(feedback_ok(o, self.sensor_only) and (self.sensor_only or o.truth_xy is not None)
                                  for o in obs.values()):
                fresh_since = None
                continue
            if not warmup_s:
                return
            # A single cached TF on graph discovery can be followed by a gap.
            if any(max(o.pose_age, o.odom_age) > 0.25 or abs(o.linear) >= SETTLE_LINEAR
                   or abs(o.angular) >= SETTLE_ANGULAR for o in obs.values()):
                fresh_since = None
                continue
            now = self.now()
            if fresh_since is None:
                fresh_since = now
            if now - fresh_since >= warmup_s:
                return
        missing = {n: [k for k, bad in (("tf", o.pose_xy is None), ("tf fresh", o.pose_age >= TF_STALE_S),
                                        ("odom", o.odom_age >= ODOM_STALE_S), ("ground truth", not self.sensor_only and o.truth_xy is None)) if bad]
                   for n, o in self.observe().items()}
        raise RuntimeError(f"not ready after {timeout:.0f} s: { {n: m for n, m in missing.items() if m} }")

    def observe(self) -> dict[str, Observation]:
        from rclpy.time import Time

        from marl_swap.ros_tools import _yaw

        now, out = self.now(), {}
        for name, ns in self.robots.items():
            pose, age, yaw = None, math.inf, None
            try:
                t = self.buffer.lookup_transform("map", f"{ns}/base_footprint", Time())
                pose = (t.transform.translation.x, t.transform.translation.y)
                yaw = _yaw(t.transform.rotation)
                age = now - Time.from_msg(t.header.stamp).nanoseconds / 1e9
            except Exception:  # noqa: BLE001 - TF not available yet
                pass
            truth = None if self.sensor_only else self.truth[name]
            speed = self.odom.get(name) if self.sensor_only else truth
            cm = self.cm[name]
            nav, self.nav[name] = self.nav[name], None
            out[name] = Observation(
                pose_xy=pose, pose_age=age, map_yaw=yaw,
                odom_age=math.inf if self.odom_at[name] is None else now - self.odom_at[name],
                truth_xy=None if truth is None else (truth.pose.pose.position.x, truth.pose.pose.position.y),
                truth_yaw=0.0 if truth is None else _yaw(truth.pose.pose.orientation),
                linear=0.0 if speed is None else math.hypot(speed.twist.twist.linear.x, speed.twist.twist.linear.y),
                angular=0.0 if speed is None else speed.twist.twist.angular.z,
                nav=nav, cm_active=abs(cm["out"]) < abs(cm["in"]) - CM_SLOWDOWN_MPS,
                amcl_sigma=amcl_sigma(self.amcl_var[name]), cmd=(cm["out"], cm["out_w"]))
        return out

    def gazebo_audit(self):
        """Keep the optional simulator guard separate from the sensor stream."""
        from marl_swap.ros_tools import _yaw

        now = self.now()
        audit = {}
        for name, msg in self.truth.items():
            if msg is None:
                continue
            stamp = msg.header.stamp
            if -CLOCK_SKEW_S <= now - (stamp.sec + stamp.nanosec * 1e-9) <= ODOM_STALE_S:
                p = msg.pose.pose
                audit[name] = Observation(None, math.inf, math.inf, (p.position.x, p.position.y), _yaw(p.orientation))
        return audit

    def apply(self, commands: list[Command]) -> None:
        if self.dry_run:
            raise RuntimeError("Dry run cannot send motion commands")
        from marl_swap.ros_tools import edge_path

        for c in commands:
            if c.kind == "follow":
                a = nav_waypoint(self.grid, c.move.source)
                b = nav_waypoint(self.grid, c.move.target)
                goal = self.FollowPath.Goal(path=edge_path(self.node, a, b), controller_id="FollowPath",
                                            goal_checker_id=goal_checker(self.grid, c.move.target))
                self.goal_seq[c.robot] += 1
                seq = self.goal_seq[c.robot]
                future = self.clients[c.robot].send_goal_async(goal)
                future.add_done_callback(lambda f, n=c.robot, s=seq: self._accepted(n, s, f))
            elif c.kind == "speed_limit":
                self.limit[c.robot] = (c.percent, self.now() + 1.0)
            elif c.kind == "cancel_all":
                for name, handle in self.handles.items():
                    if handle is not None:
                        handle.cancel_goal_async()
                    self.limit[name] = None

    def _accepted(self, name: str, seq: int, future) -> None:
        handle = future.result()
        if seq != self.goal_seq[name]:
            if handle is not None and handle.accepted:
                handle.cancel_goal_async()
            return
        if handle is None or not handle.accepted:
            self.nav[name] = "rejected"
            return
        self.handles[name] = handle
        handle.get_result_async().add_done_callback(lambda f: self._result(name, seq, f))

    def _result(self, name: str, seq: int, future) -> None:
        if seq == self.goal_seq[name]:
            self.nav[name] = _STATUS.get(future.result().status, str(future.result().status))

    def publish_limits(self) -> None:
        now = self.now()
        for name, limit in self.limit.items():
            if limit is None:
                continue
            percent, until = limit
            if now > until:
                self.limit[name] = None
                continue
            message = self.SpeedLimit(percentage=True, speed_limit=float(percent))
            message.header.stamp = self.node.get_clock().now().to_msg()
            self.limiters[name].publish(message)

    def run(self, controller: Controller) -> None:
        period = 1.0 / LOOP_HZ
        next_step = self.now()
        while not controller.done:
            self.rclpy.spin_once(self.node, timeout_sec=0.01)
            if self.now() < next_step:
                continue
            next_step += period
            audit = self.gazebo_audit() if self.sensor_only else None
            self.apply(controller.step(self.now(), self.observe(), audit=audit))
            self.publish_limits()
        settle = self.now() + 1.0
        while self.now() < settle:                      # let cancels and limits go out
            self.rclpy.spin_once(self.node, timeout_sec=0.05)
            self.publish_limits()

    def close(self) -> None:
        self.node.destroy_node()
        self.rclpy.try_shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Challenge 2 ROS 2 executor (PLAN step 6)")
    parser.add_argument("command", choices=("spawn-file", "run"))
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--id")
    parser.add_argument("--method", choices=METHODS, default="cbs_adg")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="DQN weights for --method dqn")
    parser.add_argument("--no-delays", action="store_true")
    parser.add_argument("--sensor-replay", action="store_true")
    parser.add_argument("--grid", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    grid = ArenaGrid.load(args.grid)
    scenario, reference = load_scenario(args.scenario, args.id)
    if args.command == "spawn-file":
        text = spawn_yaml(grid, scenario)
        if args.out:
            args.out.write_text(text)
        print(text, end="")
        return 0
    use_delays = not args.no_delays
    log = EventLog()
    paths = gates = None
    if args.method == "follow" and reference:
        paths = reference["paths"]
        if reference["blocked"] is not None and scenario.delays and use_delays:
            gates = h_gates(paths, scenario, reference["blocked"])
    dispatch, info = make_dispatch(grid, scenario, args.method, paths, gates, args.model)
    if args.method == "dqn":
        log.meta["model"] = str(args.model)
    log.meta.update(method=args.method, scenario=scenario.id, platform="gazebo",
                    variant="delay" if use_delays and scenario.delays else "no_delay",
                    map_sha256=grid.meta.map_sha256, spec_version=SPEC_VERSION, git_commit=_git_commit(),
                    t_step_s=T_STEP_S)
    if args.sensor_replay and not info.get("nominal_valid"):
        raise RuntimeError("Invalid CBS replay plan")
    log.meta["sensor_only"] = args.sensor_replay
    io = RosIO(grid, scenario.starts, sensor_only=args.sensor_replay, audit_truth=True)
    try:
        from marl_swap.ros_tools import loaded_footprints
        try:
            log.meta["footprints_loaded"] = loaded_footprints(io.node, io.robots.values())
        except Exception as error:  # noqa: BLE001 - recorded, not fatal
            log.meta["footprints_loaded"] = {"error": str(error)}
        try:
            io.wait_ready(warmup_s=1.5 if args.sensor_replay else 0.0)
        except RuntimeError as error:
            print(f"Startup failed before dispatch: {error}", file=sys.stderr)
            return os.EX_TEMPFAIL
        if args.sensor_replay:
            from marl_swap.manual_swap import check_clearance, start_cell
            obs = io.observe()
            xy = {n: o.pose_xy for n, o in obs.items()}
            if any(start_cell(grid, n, xy[n]) != c for n, c in scenario.starts.items()):
                raise RuntimeError("Localised replay starts do not match the requested cells")
            check_clearance(grid, scenario.starts, xy)
        controller = Controller(grid, scenario, dispatch, use_delays, log=log, sensor_only=args.sensor_replay)
        io.run(controller)
    finally:
        io.close()
    return write_result(log, info, controller, args.out)


def write_result(log, info, controller, out):
    log.metrics.update(info, **controller.metrics())
    if out:
        log.write(out)
        columns = ["t"] + [f"{n}_{k}" for n in controller.robot for k in TRACE_FIELDS]
        out.with_suffix(".trace.json").write_text(
            json.dumps({"columns": columns, "units": TRACE_UNITS, "rows": controller.trace}))
    print(json.dumps(log.metrics, indent=1))
    return 0 if log.metrics["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
