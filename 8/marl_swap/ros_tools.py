"""ROS 2 helpers for the Gazebo line (PLAN G3/G6). Run from the Lab 8 folder with ROS sourced.

    python3 -m marl_swap.ros_tools footprints [--out FILE]
        Read the footprints, inflation radius and goal tolerance each robot has
        actually loaded (SPEC §2.4 start-up log) and compare them with the tuning file.
    python3 -m marl_swap.ros_tools drive --robot tb_lab8_a --cells 6,18 7,18 8,18 ...
                                         [--speed-limit 20]
        Send one FollowPath goal per edge, wait for each, and record the duration,
        the result and the largest distance of base_footprint from the edge (TF).
        With /<robot>/ground_truth (p3d, PLAN G4) also the true offset and arrival
        error, the AMCL error on arrival and the robot's speed. --speed-limit publishes
        a Nav2 SpeedLimit in percent first (PLAN G5) and clears it afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import yaml

from marl_swap.grid_builder import DEFAULT_OUT, ArenaGrid

LAB8 = Path(__file__).resolve().parents[1]
RESULTS = LAB8 / "results" / "challenge2"
ROBOTS = ("tb_lab8_a", "tb_lab8_b", "tb_lab8_c")

# (node path below the robot namespace, parameter names)
FOOTPRINT_PARAMETERS = {
    "global_costmap/global_costmap": ["footprint", "inflation_layer.inflation_radius",
                                      "robot_radius"],
    "local_costmap/local_costmap": ["footprint", "inflation_layer.inflation_radius"],
    # Humble 1.1.x: an approach polygon follows Stop.footprint_topic when set, and acts when
    # more than Stop.max_points scan points fall inside (min_points is the Iron+ name, ignored)
    "collision_monitor": ["Stop.footprint_topic", "Stop.max_points", "Stop.action_type",
                          "Stop.time_before_collision"],
    "controller_server": ["goal_checker.xy_goal_tolerance", "goal_checker.yaw_goal_tolerance",
                          "FollowPath.desired_linear_vel", "FollowPath.use_rotate_to_heading"],
}


def _value(parameter_value):
    """rcl_interfaces/ParameterValue -> Python."""
    kind = parameter_value.type
    fields = {1: "bool_value", 2: "integer_value", 3: "double_value", 4: "string_value",
              5: "byte_array_value", 6: "bool_array_value", 7: "integer_array_value",
              8: "double_array_value", 9: "string_array_value"}
    if kind == 0:
        return None
    value = getattr(parameter_value, fields[kind])
    return list(value) if kind >= 5 else value


def get_parameters(node, target: str, names: list[str], timeout: float = 5.0) -> dict:
    import rclpy
    from rcl_interfaces.srv import GetParameters

    client = node.create_client(GetParameters, f"{target}/get_parameters")
    try:
        if not client.wait_for_service(timeout_sec=timeout):
            return {"error": f"{target} has no parameter service"}
        future = client.call_async(GetParameters.Request(names=names))
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
        if not future.done() or future.result() is None:
            return {"error": f"{target} did not answer"}
        return {name: _value(v) for name, v in zip(names, future.result().values)}
    finally:
        node.destroy_client(client)


def published_polygon(node, topic: str, timeout: float = 5.0):
    """One geometry_msgs/PolygonStamped from a latched-or-periodic footprint topic."""
    import rclpy
    from geometry_msgs.msg import PolygonStamped

    received = []
    subscription = node.create_subscription(PolygonStamped, topic, received.append, 10)
    deadline = time.monotonic() + timeout
    while not received and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(subscription)
    if not received:
        return None
    return [[round(p.x, 6), round(p.y, 6)] for p in received[0].polygon.points]


def loaded_footprints(node, robots=ROBOTS) -> dict:
    loaded = {}
    for robot in robots:
        nodes = {path: get_parameters(node, f"/{robot}/{path}", names)
                 for path, names in FOOTPRINT_PARAMETERS.items()}
        topic = nodes["collision_monitor"].get("Stop.footprint_topic")
        if topic:
            topic = topic if topic.startswith("/") else f"/{robot}/{topic}"
            nodes["collision_monitor"]["polygon_from_topic"] = published_polygon(node, topic)
        loaded[robot] = nodes
    return loaded


def _polygon(value):
    if isinstance(value, str):
        value = yaml.safe_load(value)
    if value and not isinstance(value[0], (list, tuple)):   # flat [x0, y0, x1, y1, ...]
        value = [value[i:i + 2] for i in range(0, len(value), 2)]
    return [tuple(round(float(c), 6) for c in point) for point in value]


def expected_footprints(tuning_file: Path) -> dict:
    tuning = yaml.safe_load(Path(tuning_file).read_text())
    r = tuning["body_radius_m"] + tuning["body_clearance_m"]
    square = [(r, r), (r, -r), (-r, -r), (-r, r)]
    if "footprint_front_m" in tuning:
        f, b, h = tuning["footprint_front_m"], tuning["footprint_rear_m"], tuning["footprint_half_width_m"]
        outline = [(f, h), (f, -h), (-b, -h), (-b, h)]
    else:
        outline = square
    return {"planner": [tuple(round(c, 6) for c in p) for p in square],
            "controller": [tuple(round(c, 6) for c in p) for p in outline],
            "goal_tolerance": tuning["goal_position_tolerance_m"]}


def _close(polygon, expected, tolerance=1e-5) -> bool:
    return len(polygon) == len(expected) and all(
        math.dist(p, q) <= tolerance for p, q in zip(polygon, expected))


def _same_shape(polygon, expected, tolerance=1e-3) -> bool:
    """Equal up to a rigid motion: the published footprint is in the costmap's odom frame."""
    if len(polygon) != len(expected):
        return False
    n = len(expected)
    def distances(points):
        return [math.dist(points[i], points[j]) for i in range(n) for j in range(i + 1, n)]
    target = distances(expected)
    return any(all(abs(a - b) <= tolerance for a, b in zip(distances(polygon[k:] + polygon[:k]), target))
               for k in range(n))


def check_footprints(loaded: dict, expected: dict) -> list[str]:
    problems = []
    for robot, nodes in loaded.items():
        for path, values in nodes.items():
            if "error" in values:
                problems.append(f"{robot}: {values['error']}")
        try:
            pairs = [("global_costmap/global_costmap", "footprint", "planner", _close),
                     ("local_costmap/local_costmap", "footprint", "controller", _close),
                     ("collision_monitor", "polygon_from_topic", "controller", _same_shape)]
            for path, name, kind, matches in pairs:
                got = nodes[path].get(name)
                if got is None or not matches(_polygon(got), expected[kind]):
                    problems.append(f"{robot}: {path} {name} = {got}, expected {expected[kind]}")
            tolerance = nodes["controller_server"]["goal_checker.xy_goal_tolerance"]
            if not math.isclose(tolerance, expected["goal_tolerance"]):
                problems.append(f"{robot}: xy_goal_tolerance {tolerance}, expected {expected['goal_tolerance']}")
        except (KeyError, TypeError) as error:
            problems.append(f"{robot}: cannot read {error}")
    return problems


# ---------------------------------------------------------------- driving
def edge_path(node, start_xy, end_xy, spacing=0.05):
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Path as NavPath

    path = NavPath()
    path.header.frame_id = "map"
    path.header.stamp = node.get_clock().now().to_msg()
    yaw = math.atan2(end_xy[1] - start_xy[1], end_xy[0] - start_xy[0])
    count = max(1, round(math.dist(start_xy, end_xy) / spacing))
    for k in range(count + 1):
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x = start_xy[0] + (end_xy[0] - start_xy[0]) * k / count
        pose.pose.position.y = start_xy[1] + (end_xy[1] - start_xy[1]) * k / count
        pose.pose.orientation.z, pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        path.poses.append(pose)
    return path


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def set_speed_limit(node, publisher, percent: float, seconds: float = 1.0) -> None:
    """Publish a percentage SpeedLimit for a while (0 clears it), so a late match still gets it."""
    import rclpy
    from nav2_msgs.msg import SpeedLimit

    message = SpeedLimit(percentage=True, speed_limit=float(percent))
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        message.header.stamp = node.get_clock().now().to_msg()
        publisher.publish(message)
        rclpy.spin_once(node, timeout_sec=0.1)


def drive(robot: str, cells: list[tuple[int, int]], grid: ArenaGrid, timeout: float = 60.0,
          speed_limit: float | None = None) -> dict:
    import rclpy
    from action_msgs.msg import GoalStatus
    from nav2_msgs.action import FollowPath
    from nav2_msgs.msg import SpeedLimit
    from nav_msgs.msg import Odometry
    from rclpy.action import ActionClient
    from rclpy.parameter import Parameter
    from tf2_ros import Buffer, TransformListener

    from marl_swap.geometry import point_segment_distance

    rclpy.init()
    node = rclpy.create_node("marl_swap_drive", parameter_overrides=[
        Parameter("use_sim_time", Parameter.Type.BOOL, True)])
    buffer = Buffer()
    TransformListener(buffer, node)
    client = ActionClient(node, FollowPath, f"/{robot}/follow_path")
    clock = node.get_clock()
    truth: dict = {}

    def on_truth(message):
        pose, twist = message.pose.pose, message.twist.twist
        truth.update(xy=(pose.position.x, pose.position.y), yaw=_yaw(pose.orientation),
                     speed=math.hypot(twist.linear.x, twist.linear.y))

    node.create_subscription(Odometry, f"/{robot}/ground_truth", on_truth, 10)
    limiter = node.create_publisher(SpeedLimit, f"/{robot}/speed_limit", 10)

    def now():
        return clock.now().nanoseconds / 1e9

    def pose():
        try:
            t = buffer.lookup_transform("map", f"{robot}/base_footprint", rclpy.time.Time())
            return (t.transform.translation.x, t.transform.translation.y)
        except Exception:  # noqa: BLE001 - TF not ready yet
            return None

    if not client.wait_for_server(timeout_sec=20):
        raise RuntimeError(f"/{robot}/follow_path is not available; start make nav first")
    deadline = time.monotonic() + 20
    while (pose() is None or not truth) and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    if speed_limit is not None:
        set_speed_limit(node, limiter, speed_limit)
    edges = []
    for source, target in zip(cells, cells[1:]):
        a, b = grid.to_map(grid.center(source)), grid.to_map(grid.center(target))
        goal = FollowPath.Goal(path=edge_path(node, a, b), controller_id="FollowPath",
                               goal_checker_id="goal_checker")
        heading = math.atan2(b[1] - a[1], b[0] - a[0])
        turn = (None if "yaw" not in truth else
                abs(math.degrees(math.remainder(heading - truth["yaw"], math.tau))))
        true_worst, speeds, last_sample, trace = 0.0, [], None, []
        started = now()
        future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, future, timeout_sec=10)
        handle = future.result()
        if handle is None or not handle.accepted:
            edges.append({"source": source, "target": target, "status": "rejected"})
            break
        result = handle.get_result_async()
        worst, last = 0.0, None
        while not result.done() and now() - started < timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            here = pose()
            if here is not None:
                last = here
                worst = max(worst, point_segment_distance(here, a, b))
            if truth and truth.get("xy") is not last_sample:
                last_sample = truth["xy"]
                true_worst = max(true_worst, point_segment_distance(last_sample, a, b))
                speeds.append(truth["speed"])
                trace.append([round(now() - started, 3), *(round(v, 4) for v in last_sample),
                              round(truth["yaw"], 4), round(truth["speed"], 4),
                              *((round(v, 4) for v in here) if here else (None, None))])
        status = result.result().status if result.done() else None
        final = pose() or last
        moving = [v for v in speeds if v > 0.02]
        true_final = truth.get("xy")
        edges.append({
            "source": source, "target": target,
            "status": {GoalStatus.STATUS_SUCCEEDED: "succeeded", GoalStatus.STATUS_ABORTED: "aborted",
                       GoalStatus.STATUS_CANCELED: "canceled", None: "timeout"}.get(status, str(status)),
            "duration_s": round(now() - started, 3),
            "max_offset_from_edge_m": round(worst, 4),
            "final_error_m": None if final is None else round(math.dist(final, b), 4),
            "edge_clearance_m": grid.edge_clearance_m.get(tuple(sorted((source, target)))),
            "turn_deg": None if turn is None else round(turn, 1),
            "true_max_offset_m": round(true_worst, 4) if true_final else None,
            "true_final_error_m": round(math.dist(true_final, b), 4) if true_final else None,
            "amcl_error_m": round(math.dist(final, true_final), 4) if true_final and final else None,
            "peak_speed_mps": round(max(speeds), 4) if speeds else None,
            "mean_moving_speed_mps": round(sum(moving) / len(moving), 4) if moving else None,
            "trace": {"columns": ["t", "true_x", "true_y", "true_yaw", "speed", "tf_x", "tf_y"],
                      "rows": trace},
        })
        if edges[-1]["status"] != "succeeded":
            break
    if speed_limit is not None:
        set_speed_limit(node, limiter, 0.0)
    node.destroy_node()
    rclpy.shutdown()
    return {"robot": robot, "cells": cells, "speed_limit_percent": speed_limit, "edges": edges}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fp = sub.add_parser("footprints")
    fp.add_argument("--tuning", type=Path, default=LAB8 / "config" / "nav_tuning_swap.yaml")
    fp.add_argument("--out", type=Path, default=RESULTS / "footprints_loaded.json")
    dv = sub.add_parser("drive")
    dv.add_argument("--robot", default="tb_lab8_a")
    dv.add_argument("--cells", nargs="+", required=True, help="i,j cells in order")
    dv.add_argument("--speed-limit", type=float, help="percent of the normal speed (PLAN G5)")
    dv.add_argument("--out", type=Path)
    args = parser.parse_args()

    if args.command == "footprints":
        import rclpy
        from rclpy.parameter import Parameter

        rclpy.init()
        node = rclpy.create_node("marl_swap_footprints", parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        loaded = loaded_footprints(node)
        node.destroy_node()
        rclpy.shutdown()
        expected = expected_footprints(args.tuning)
        problems = check_footprints(loaded, expected)
        report = {"tuning_file": str(args.tuning), "expected": expected, "loaded": loaded,
                  "problems": problems}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1, default=list))
        print(json.dumps({"problems": problems, "saved": str(args.out)}, indent=1))
        raise SystemExit(1 if problems else 0)

    grid = ArenaGrid.load(DEFAULT_OUT)
    cells = [tuple(int(v) for v in text.split(",")) for text in args.cells]
    missing = [c for c in cells if c not in grid.cells]
    if missing:
        raise SystemExit(f"Cells outside V_main: {missing}")
    report = drive(args.robot, cells, grid, speed_limit=args.speed_limit)
    out = args.out or RESULTS / "drive" / f"{args.robot}_{int(time.time())}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps([{k: v for k, v in e.items() if k != "trace"} for e in report["edges"]], indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
