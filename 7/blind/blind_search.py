#!/usr/bin/env python3
"""Lab 7 blind search: find the three signs without a given map, confirm and
store each room's entrance pose, then park inside the target fruit's room.

Needs (SIM): make sim, make mapping, make nav, make decode. Then make blind.
Camera input: aruco_opencv_msgs/ArucoDetection from `make decode` (scripts/camera_decoder.py):
per frame its stamp, camera frame and each sign's pose relative to the camera, no image.
Here TF at that stamp puts each sign on the map.
Options before --ros-args: --arena practice|real picks the arena-scale settings and the
SIM sign key (default: $ARENA or practice); --config FILE overrides the settings file
(default: blind/config.yaml, or blind/config_real.yaml for ARENA=real).

Phase 1 EXPLORE (goal-oriented)
  * spin once at the start;
  * a sign sighted in any frame (even while driving) interrupts travel: go to
    its entrance pose (sign pose + LiDAR map, blind/room_geometry.py), read 3
    fresh consecutive frames there and store that entrance pose;
  * otherwise look through a door not yet looked through (mission.room_look: doors,
    blind/doors.py): every doorway of the live map, its room side told by which side
    is closed by walls; the stop is on the corridor side of the door's midpoint,
    facing straight through it; best gain per distance first. A robot inside a room
    with no door left to look through first leaves by that room's door. A room whose
    sign is confirmed is done (one sign per room) and is never looked into again.
    (mission.room_look: pockets is the earlier corridor stop per room-like region,
    blind/coverage.next_room_look);
  * only if every door has been looked through and a sign is still missing:
    camera-coverage safety net (blind/coverage.next_view, mode "all");
  * ends when every sign's entrance is confirmed.
Phase 2 PARK
  * exactly one confirmed room must hold the target fruit;
  * go to its stored entrance pose, re-read the sign (camera check);
  * fuse camera (sign bearing, identity, wall normal) and live LiDAR (range to
    the back wall) for the room axis; parking pose from the LiDAR map profile;
  * drive in, verify, stop.
Any failure stops the mission (no guessing), as in Task 2.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
sys.path[:0] = [str(HERE), str(LAB / "scripts")]

from action_msgs.msg import GoalStatus  # noqa: E402
from builtin_interfaces.msg import Duration as DurationMsg  # noqa: E402
from aruco_opencv_msgs.msg import ArucoDetection  # noqa: E402
from geometry_msgs.msg import Point, Twist  # noqa: E402
from nav2_msgs.action import BackUp, NavigateToPose, Spin  # noqa: E402
from nav_msgs.msg import OccupancyGrid, Odometry  # noqa: E402
import rclpy  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import QoSProfile, ReliabilityPolicy  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from rclpy.time import Time  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from rclpy.utilities import remove_ros_args  # noqa: E402
from tf2_ros import Buffer, TransformException, TransformListener  # noqa: E402
from visualization_msgs.msg import Marker, MarkerArray  # noqa: E402

from coverage import CameraCoverage, next_room_look  # noqa: E402
from doors import detect_doors, looked_rooms, next_door_look, next_room_turn, room_unfinished, turn_around  # noqa: E402
from escape import choose_twist  # noqa: E402
from grid import escape_target, Grid, line_of_sight, on_wall, reachable_mask, wall_facing  # noqa: E402
from arenas import arena_name  # noqa: E402
import settings  # noqa: E402
from room_geometry import park_pose, room_box, room_profile, rooms_left_to_right, view_pose  # noqa: E402
from spawn import read_record as read_spawn_record  # noqa: E402
from vision import glimpse_geometry, MarkerTrack, observe_pose, quaternion_matrix  # noqa: E402


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


@dataclass
class Frame:
    stamp_ns: int
    ids: frozenset
    still: bool


class MissionError(RuntimeError):
    pass


class BlindSearch(Node):
    def __init__(self, cfg: dict, arena: str = "practice", config_file: Path = HERE / "config.yaml"):
        super().__init__("lab7_blind_search")
        self.arena = arena_name(arena)
        self.config_file = config_file
        self.robot = self.declare_parameter("robot_name", "").value
        if not self.robot.startswith("tb_"):
            raise ValueError("Set robot_name to the full tb_<NAME> namespace")
        sim = self.get_parameter("use_sim_time").value
        self.cfg = cfg = settings.for_robot(cfg, self.robot, sim)
        cam = cfg["camera"]
        self.get_logger().info(f"Search camera HFOV {cam['hfov_deg']:.2f} deg"
                               + (f" (edges {cam['half_left_deg']:.1f} left, {cam['half_right_deg']:.1f} right)"
                                  if "half_left_deg" in cam else ""))
        self.base_frame = f"{self.robot}/base_footprint"
        tuning = settings.load(settings.nav_tuning_path(self.arena))
        # controller footprint around base_footprint (front, rear, half width), for the escape
        self.footprint = tuple(float(tuning.get(k, d)) for k, d in (
            ("footprint_front_m", 0.05), ("footprint_rear_m", 0.115), ("footprint_half_width_m", 0.1)))

        mission = yaml.safe_load((LAB / ("config/sim_mission.yaml" if sim else "config/real_mission.yaml")).read_text())
        self.target_fruit = mission.get("target_fruit")
        # side and dictionary are the decoder's (same settings.marker_task); here only the key
        self.key, marker_side, _ = settings.marker_task(cfg, self.arena, sim)
        if self.target_fruit not in self.key.values():
            raise ValueError(f"target_fruit {self.target_fruit!r} is not in the marker key {self.key}")

        self.coverage = CameraCoverage(0.05, settings.coverage_settings(cfg, marker_side))
        self.room_look = settings.room_look_method(cfg)
        self.door_settings = settings.door_settings(cfg)
        self.debug_doors: list = []            # (j1, j2) of the doors found at the last plan
        self.plan_maps: list = []              # (stop number, map) of each exploration plan, saved with the result

        self.lock = threading.RLock()
        self.grid: Grid | None = None
        self.costmap: Grid | None = None
        self.twist = (0.0, 0.0)
        self.tracks = {mid: self.new_track(mid, label) for mid, label in self.key.items()}
        # readings too oblique or too near to place a sign: only a hint to look from in front
        self.glimpses = {mid: deque(maxlen=50) for mid in self.key}
        self.glimpse_looks: dict[int, int] = {}
        self.frames: deque[Frame] = deque(maxlen=90)
        self.last_seen_ns: dict[int, int] = {}
        self.confirm_attempts: dict[int, int] = {}
        self.entrances: dict[int, dict] = {}   # marker id -> confirmed entrance record
        self.sign_axes: dict[int, tuple] = {}  # marker id -> (sign xy, facing) of a confirmed sign
        self.room_boxes: dict = {}             # marker id -> RoomBox: floor of a confirmed room
        self.deferred: dict[int, tuple] = {}   # marker id -> (observation count, stops reached) when deferred
        self.stops_reached = 0                 # exploration stops arrived at (a deferred sign waits for the next)
        self.revisited: set[int] = set()       # signs REVISIT has gone back for
        self.room_turn = cfg.get("room_turn") or {}
        self.turned_rooms: list = []           # door midpoints of the rooms turned round in (or given up)
        self.scan = None
        self.debug_poses: dict[str, tuple] = {}
        self.result: dict = {"stops": [], "entrances": {}}
        self.started = time.monotonic()
        self.active_goal = None

        sensors = ReentrantCallbackGroup()
        images = MutuallyExclusiveCallbackGroup()
        reliable = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, "/map", self.on_map, reliable, callback_group=sensors)
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", self.on_costmap,
                                 reliable, callback_group=sensors)
        self.create_subscription(Odometry, f"/{self.robot}/odom", self.on_odom,
                                 QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT),
                                 callback_group=sensors)
        self.create_subscription(LaserScan, f"/{self.robot}/scan", self.on_scan,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
                                 callback_group=sensors)
        # reliable, depth 10: a frame is a few hundred bytes, and a lost one would break a confirm streak
        self.create_subscription(ArucoDetection, f"/{self.robot}/{cfg['camera']['detections_topic']}",
                                 self.on_detections, QoSProfile(depth=10), callback_group=images)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.nav = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.spin_client = ActionClient(self, Spin, "/spin")
        self.backup_client = ActionClient(self, BackUp, "/backup")
        self.cmd_vel = self.create_publisher(Twist, f"/{self.robot}/cmd_vel", 1)
        self.debug_pub = self.create_publisher(MarkerArray, f"/{self.robot}/blind/debug", 1)
        self.create_timer(1.0, self.publish_debug, callback_group=sensors)

    # ------------------------------------------------------------------ callbacks
    def on_map(self, msg):
        grid = Grid.from_msg(msg)
        with self.lock:
            self.grid = grid

    def on_costmap(self, msg):
        grid = Grid.from_msg(msg, occupied_threshold=99, free_threshold=98)
        with self.lock:
            self.costmap = grid

    def on_odom(self, msg):
        t = msg.twist.twist
        self.twist = (math.hypot(t.linear.x, t.linear.y), t.angular.z)

    def on_scan(self, msg):
        self.scan = msg

    def is_still(self) -> bool:
        cam = self.cfg["camera"]
        return abs(self.twist[0]) < cam["still_linear_mps"] and abs(self.twist[1]) < cam["still_angular_radps"]

    def on_detections(self, msg):
        """One decoded camera frame: the signs in it, each as a pose relative to the camera."""
        stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds
        still = self.is_still()
        markers = [m for m in msg.markers if int(m.marker_id) in self.key]
        detected = set()
        try:
            tf = self.tf_buffer.lookup_transform("map", msg.header.frame_id, msg.header.stamp,
                                                 timeout=Duration(seconds=0.15))
        except TransformException:
            with self.lock:
                self.frames.append(Frame(stamp_ns, frozenset(), still))
            return
        q, p = tf.transform.rotation, tf.transform.translation
        R = quaternion_matrix(q.x, q.y, q.z, q.w)
        t = np.array([p.x, p.y, p.z])
        v = self.cfg["vision"]
        for m in markers:
            o, p_cam = m.pose.orientation, m.pose.position
            obs = observe_pose(quaternion_matrix(o.x, o.y, o.z, o.w), (p_cam.x, p_cam.y, p_cam.z),
                               R, t, stamp_ns, still)
            if obs is None or obs.distance > v["sighted_max_distance"]:
                continue
            mid = int(m.marker_id)
            if v["min_distance"] <= obs.distance and obs.view_angle_deg <= v["sighted_max_view_deg"]:
                detected.add(mid)
                with self.lock:
                    self.tracks[mid].add(obs)
            else:
                with self.lock:
                    self.glimpses[mid].append(obs)
        # Confirmation streaks and revisits must not count rejected PnP readings.
        with self.lock:
            self.frames.append(Frame(stamp_ns, frozenset(detected), still))
            for mid in detected:
                self.last_seen_ns[mid] = stamp_ns
            grid = self.grid
        if grid is not None and abs(self.twist[1]) < self.cfg["camera"]["coverage_max_turn_radps"]:
            cam_yaw = math.atan2(R[1, 2], R[0, 2])  # optical z axis = viewing direction
            with self.lock:
                self.coverage.mark(grid, t[0], t[1], cam_yaw)

    # ------------------------------------------------------------------ helpers
    def log(self, text):
        self.get_logger().info(text)

    def snapshot(self):
        with self.lock:
            return self.grid, self.costmap, self.coverage.snapshot()

    def wait_until(self, predicate, timeout, what):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.1)
        raise MissionError(f"Timed out waiting for {what}")

    def robot_pose(self):
        tf = self.tf_buffer.lookup_transform("map", self.base_frame, Time())
        q, p = tf.transform.rotation, tf.transform.translation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return p.x, p.y, yaw

    def new_track(self, mid, label, observations=()):
        v = self.cfg["vision"]
        return MarkerTrack(mid, label, list(observations), max_distance=v["estimate_max_distance"],
                           max_view_deg=v["estimate_max_view_deg"], min_distance=v["min_distance"])

    def confirmed(self, mid) -> bool:
        return mid in self.entrances

    def sighted(self, mid) -> bool:
        with self.lock:
            v = self.cfg["vision"]
            return bool(self.tracks[mid].good(max_distance=v["sighted_max_distance"],
                                              max_view_deg=v["sighted_max_view_deg"]))

    def pending_id(self):
        """A sighted sign whose entrance is not confirmed yet (interrupts exploration travel)."""
        limit = self.cfg["mission"]["max_confirm_attempts"]
        candidates = [mid for mid in self.key if self.sighted(mid) and not self.confirmed(mid)
                      and self.confirm_attempts.get(mid, 0) < limit
                      and self._deferral_over(mid)]
        if not candidates:
            return None
        x, y, _ = self.robot_pose()
        with self.lock:
            estimates = {mid: self.tracks[mid].estimate() for mid in candidates}
            return min((mid for mid in candidates if estimates[mid] is not None),
                       key=lambda mid: math.hypot(*(estimates[mid][0] - (x, y))), default=None)

    def look_at_glimpse(self):
        """Go and look from in front at a sign that was only read too obliquely or too near.

        True when a trip was made (at most max_confirm_attempts per sign). A good reading on
        the way makes the sign pending, and confirm_entrance takes over.
        """
        limit = self.cfg["mission"]["max_confirm_attempts"]
        grid, _, _ = self.snapshot()
        for mid, label in self.key.items():
            if self.confirmed(mid) or self.sighted(mid) or self.glimpse_looks.get(mid, 0) >= limit:
                continue
            with self.lock:
                seen = list(self.glimpses[mid])
            rough = glimpse_geometry(seen, grid, self.cfg["vision"].get("wall_facing_radius", 0.25))
            pose = None if rough is None else self.sign_look_pose(mid, rough)
            if pose is None:
                continue
            self.glimpse_looks[mid] = self.glimpse_looks.get(mid, 0) + 1
            self.log(f"GLIMPSE {label}: read {len(seen)} times too obliquely or too near, about "
                     f"({rough[0][0]:.2f}, {rough[0][1]:.2f}); looking from in front")
            with self.lock:
                self.glimpses[mid].clear()
            if self.move_to_view(pose, f"{label} glimpse", interrupt=self.pending_id) == "succeeded":
                self.stops_reached += 1
                self.dwell()
            return True
        return False

    def _deferral_over(self, mid):
        """A deferred sign is tried again once seen 10 more times and from the next stop.

        Counting frames alone let it interrupt every new exploration goal at once: the real
        camera sends 24 frames a second, so ten more sightings came within half a second of
        each deferral, and the robot re-planned the same stop seven times without moving.
        """
        if mid not in self.deferred:
            return True
        count, stops = self.deferred[mid]
        return self.observation_count(mid) >= count + 10 and self.stops_reached > stops

    def wait_future(self, future, timeout):
        deadline = time.monotonic() + timeout
        while not future.done() and time.monotonic() < deadline:
            time.sleep(0.05)
        return future.done()

    def stop_robot(self):
        handle, self.active_goal = self.active_goal, None
        if handle is not None:  # Nav2 would keep driving an accepted goal
            self.wait_future(handle.cancel_goal_async(), 3.0)
        for _ in range(3):
            self.cmd_vel.publish(Twist())
            time.sleep(0.05)

    def dwell(self, seconds=None):
        time.sleep(self.cfg["mission"]["dwell_s"] if seconds is None else seconds)

    def look_still(self, seconds, frames) -> bool:
        """Stand still for seconds and until that many frames were taken standing still, all newer
        than the stop. False when the robot does not come to rest or the camera gives none."""
        self.stop_robot()
        limit = time.monotonic() + 3.0
        while not self.is_still():
            if time.monotonic() > limit:
                return False
            time.sleep(0.02)
        still_ns, t0 = self.get_clock().now().nanoseconds, time.monotonic()
        while time.monotonic() < t0 + seconds + 3.0:
            with self.lock:
                fresh = sum(f.still and f.stamp_ns > still_ns for f in self.frames)
            if fresh >= frames and time.monotonic() >= t0 + seconds:
                return True
            time.sleep(0.02)
        return False

    # ------------------------------------------------------------------ motion
    def navigate(self, x, y, yaw, interrupt=None, label="goal") -> str:
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(x), float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        self.debug_poses["goal"] = (x, y, yaw)
        self.log(f"-> {label}: ({x:.2f}, {y:.2f}, {yaw:.2f})")
        send = self.nav.send_goal_async(goal)
        if not self.wait_future(send, 10.0):
            return "no_answer"
        handle = send.result()
        if handle is None or not handle.accepted:
            return "rejected"
        self.active_goal = handle
        result = handle.get_result_async()
        deadline = time.monotonic() + self.cfg["mission"]["goal_timeout_s"]
        while not result.done():
            if interrupt is not None and interrupt() is not None:
                self.wait_future(handle.cancel_goal_async(), 5.0)
                self.wait_future(result, 5.0)
                self.stop_robot()
                return "interrupted"
            if time.monotonic() > deadline:
                self.wait_future(handle.cancel_goal_async(), 5.0)
                return "timeout"
            time.sleep(0.1)
        self.active_goal = None
        status = result.result().status
        return "succeeded" if status == GoalStatus.STATUS_SUCCEEDED else f"failed({status})"

    def arrived(self, x, y, yaw, check_yaw=True):
        m = self.cfg["mission"]
        deadline = time.monotonic() + 4.0
        while True:
            try:
                px, py, pyaw = self.robot_pose()
                dist, dyaw = math.hypot(px - x, py - y), abs(wrap(pyaw - yaw))
                if dist <= m["position_tolerance_m"] and (not check_yaw or dyaw <= m["heading_tolerance_rad"]):
                    return (px, py, pyaw)
            except TransformException:
                pass
            if time.monotonic() > deadline:
                return None
            time.sleep(0.1)

    def go(self, pose, label):
        """Navigate and verify (one recovery and retry); raise MissionError on failure."""
        res = self.navigate(*pose, label=label)
        if res != "succeeded":
            self.recover()
            res = self.navigate(*pose, label=f"{label} (retry)")
        if res != "succeeded":
            raise MissionError(f"Navigation to {label} {res}")
        measured = self.arrived(*pose)
        if measured is None:
            raise MissionError(f"Arrival at {label} could not be verified")
        return measured

    def _behaviour(self, client, goal, timeout):
        send = client.send_goal_async(goal)
        if not self.wait_future(send, 10.0) or not send.result().accepted:
            return False
        result = send.result().get_result_async()
        if not self.wait_future(result, timeout):
            return False
        return result.result().status == GoalStatus.STATUS_SUCCEEDED

    def nearest_obstacle(self):
        """(range, angle in the robot frame) of the closest valid LiDAR return, or None."""
        scan = self.scan
        if scan is None:
            return None
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        valid = np.isfinite(ranges) & (ranges > scan.range_min)
        if not valid.any():
            return None
        k = int(np.argmin(np.where(valid, ranges, np.inf)))
        return float(ranges[k]), float(angles[k])

    def clear_range(self, heading, half_width_deg=30.0):
        """Smallest LiDAR range within +/- half_width of a robot-frame heading."""
        scan = self.scan
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        cone = np.abs(np.arctan2(np.sin(angles - heading), np.cos(angles - heading))) <= math.radians(half_width_deg)
        valid = cone & np.isfinite(ranges) & (ranges > scan.range_min)
        return float(ranges[valid].min()) if valid.any() else float("inf")

    def footprint_blocked(self):
        """True when the footprint already touches the wall zone (Nav2 behaviours refuse to move)."""
        _, costmap, _ = self.snapshot()
        x, y, _ = self.robot_pose()
        near = self.nearest_obstacle()
        touch = self.cfg["recovery"]["touch_distance"]
        return (costmap is not None and costmap.value(x, y) >= 99) or (near is not None and near[0] < touch)

    def scan_points(self):
        """Valid LiDAR returns as (x, y) arrays in the base_footprint frame (None without a scan)."""
        scan = self.scan
        if scan is None:
            return None
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        valid = np.isfinite(ranges) & (ranges > scan.range_min)
        try:
            tf = self.tf_buffer.lookup_transform(self.base_frame, scan.header.frame_id, Time())
            t, q = tf.transform.translation, tf.transform.rotation
            ox, oy, oyaw = t.x, t.y, 2.0 * math.atan2(q.z, q.w)
        except TransformException:
            ox = oy = oyaw = 0.0
        r, a = ranges[valid], angles[valid] + oyaw
        return ox + r * np.cos(a), oy + r * np.sin(a)

    def escape_from_wall(self):
        """Drive to the nearest point the planner accepts as a start, checking the footprint.

        The course A* refuses a start within the inscribed radius of a wall, so a robot
        left there fails every goal at once. The target is the nearest passable cell of
        the global costmap (grid.escape_target), usually straight back out of a room the
        robot faces the back wall of. Each step steers towards it (forwards or backwards,
        whichever needs less turning) and takes the first command whose next 0.5 s keeps
        the LiDAR returns outside the controller footprint (escape.choose_twist): with a
        wall close at the side it backs out straight or with a gentle turn, and turns in
        place only where the footprint's corners clear the walls.
        """
        _, costmap, _ = self.snapshot()
        x, y, yaw = self.robot_pose()
        target = escape_target(costmap, x, y) if costmap is not None else None
        if target is None:
            return self.escape_by_lidar()
        speed = 0.05
        self.log(f"Recovery: escaping to ({target[0]:.2f}, {target[1]:.2f}), "
                 f"{math.hypot(target[0] - x, target[1] - y):.2f} m away (planner-free)")
        direction = None
        x0, y0 = x, y
        deadline = time.monotonic() + 20.0
        reached = False
        while time.monotonic() < deadline:
            x, y, yaw = self.robot_pose()
            dx, dy = target[0] - x, target[1] - y
            if math.hypot(dx, dy) < 0.03:
                reached = True
                break
            if math.hypot(x - x0, y - y0) > 0.6:
                self.get_logger().warning("Recovery: moved 0.6 m without reaching the target")
                break
            points = self.scan_points()
            if points is None:
                break
            bearing = wrap(math.atan2(dy, dx) - yaw)
            if direction is None:
                direction = 1.0 if abs(bearing) <= math.pi / 2 else -1.0
            error = bearing if direction > 0 else wrap(bearing - math.pi)
            if abs(error) > 2.0:  # passed the target: it is now at the other end
                direction, error = -direction, wrap(error - math.pi)
            w = max(-0.4, min(0.4, 1.5 * error))
            v = speed * direction * max(0.0, math.cos(error)) if abs(error) < 1.0 else 0.0
            if v == 0.0:
                v_try = speed * direction  # cannot turn here: (v, 0) and (-v, 0) are the fall-backs
                choice = choose_twist(*points, self.footprint, 0.0, w) or \
                    choose_twist(*points, self.footprint, v_try, w)
            else:
                choice = choose_twist(*points, self.footprint, v, w)
            if choice is None:
                self.get_logger().warning("Recovery: every move would touch a wall; stopping")
                break
            cmd = Twist()
            cmd.linear.x, cmd.angular.z = choice
            self.cmd_vel.publish(cmd)
            time.sleep(0.05)
        self.stop_robot()
        time.sleep(0.6)  # let the global costmap catch up with the scan
        _, costmap, _ = self.snapshot()
        x, y, _ = self.robot_pose()
        cost = costmap.value(x, y) if costmap is not None else -1
        free = 0 <= cost < 99
        self.log(f"Recovery: {'reached' if reached else 'stopped short of'} the target; "
                 f"costmap {cost} at the robot ({'planner can start here' if free else 'still blocked'})")
        return free

    def escape_by_lidar(self):
        """Without a costmap: turn away from the closest obstacle and creep clear of it."""
        clearance = self.cfg["recovery"]["wall_clearance"]
        near = self.nearest_obstacle()
        if near is None:
            return False
        if near[0] >= clearance:
            return True
        away = wrap(near[1] + math.pi)
        if self.clear_range(away) < clearance + 0.10:
            # a gap (a wall on the far side too): turning would sweep the corners into both
            # walls, so leave along the gap, forwards or backwards, whichever is clearer
            turn, direction = 0.0, (1.0 if self.clear_range(0.0) >= self.clear_range(math.pi) else -1.0)
        else:
            # drive forwards or backwards, whichever needs the smaller turn
            turn, direction = (away, 1.0) if abs(away) <= math.pi / 2 else (wrap(away - math.pi), -1.0)
        _, _, yaw0 = self.robot_pose()
        target = wrap(yaw0 + turn)
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            error = wrap(target - self.robot_pose()[2])
            if abs(error) < 0.05:
                break
            cmd = Twist()
            cmd.angular.z = math.copysign(min(0.4, max(0.15, abs(error))), error)
            self.cmd_vel.publish(cmd)
            time.sleep(0.05)
        x0, y0, _ = self.robot_pose()
        heading = 0.0 if direction > 0 else math.pi
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            near = self.nearest_obstacle()
            x, y, _ = self.robot_pose()
            if near[0] >= clearance or math.hypot(x - x0, y - y0) > 0.35:
                break
            if self.clear_range(heading) < 0.18:
                break
            cmd = Twist()
            cmd.linear.x = 0.06 * direction
            self.cmd_vel.publish(cmd)
            time.sleep(0.05)
        self.stop_robot()
        near = self.nearest_obstacle()
        self.log(f"Recovery: escaped to {near[0]:.2f} m from the nearest obstacle")
        return near[0] >= self.cfg["recovery"]["touch_distance"]

    def recover(self):
        """The course BT has no recovery: get clear of the wall before retrying.

        If the footprint already touches the wall zone, Nav2's BackUp/Spin refuse
        to move (they see a collision), so escape with direct velocity commands.
        """
        if self.footprint_blocked():
            return self.escape_from_wall()
        goal = BackUp.Goal()
        backup = float(self.cfg["recovery"]["backup_m"])
        goal.target.x = backup
        goal.speed = 0.05
        goal.time_allowance = DurationMsg(sec=10)
        if self._behaviour(self.backup_client, goal, 15.0):
            self.log(f"Recovery: backed up {backup:.2f} m")
        elif self.rotate_by(math.pi / 2):
            self.log("Recovery: back-up failed; quarter turn done")
        else:
            return self.escape_from_wall()
        time.sleep(0.6)  # let the global costmap catch up with the scan
        if self.footprint_blocked():  # the planner would still refuse to start here
            return self.escape_from_wall()
        return True

    def rotate_by(self, angle):
        goal = Spin.Goal()
        goal.target_yaw = float(angle)
        goal.time_allowance = DurationMsg(sec=40)
        return self._behaviour(self.spin_client, goal, 45.0)

    # ------------------------------------------------------------------ geometry
    def marker_geometry(self, mid, grid, since_ns=None):
        """Marker xy and facing.

        Position: PnP (fresh still observations after since_ns when given).
        Facing: the wall normal in the LiDAR map when it agrees with PnP.
        """
        with self.lock:
            track = self.tracks[mid]
            est = None
            if since_ns is not None:
                fresh = self.new_track(mid, track.label, [o for o in track.observations
                                                       if o.stamp_ns >= since_ns and o.still])
                if len(fresh.good()) >= 3:
                    est = fresh.estimate()
            est = est or track.estimate()
        if est is None:
            raise MissionError(f"No pose estimate for marker {mid}")
        xy, facing_pnp, cam, n = est
        facing = facing_pnp
        wall = wall_facing(grid, xy[0], xy[1], toward=cam,
                           radius=self.cfg["vision"].get("wall_facing_radius", 0.25))
        source = "pnp"
        if wall is not None and np.degrees(np.arccos(np.clip(np.dot(wall, facing_pnp), -1, 1))) < self.cfg["vision"]["wall_facing_agree_deg"]:
            facing, source = wall, "wall"
        return xy, facing, source, n

    def lidar_range_towards(self, xy, half_width_deg):
        """Median live LiDAR range in the direction of map point xy (None if unavailable)."""
        scan = self.scan
        if scan is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform("map", scan.header.frame_id, Time())
        except TransformException:
            return None
        q, p = tf.transform.rotation, tf.transform.translation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        bearing = wrap(math.atan2(xy[1] - p.y, xy[0] - p.x) - yaw)
        ranges = np.asarray(scan.ranges, dtype=float)
        angles = scan.angle_min + np.arange(len(ranges)) * scan.angle_increment
        near = np.abs(np.arctan2(np.sin(angles - bearing), np.cos(angles - bearing))) <= math.radians(half_width_deg)
        valid = near & np.isfinite(ranges) & (ranges > scan.range_min) & (ranges < scan.range_max)
        if valid.sum() < 2:
            return None
        return float(np.median(ranges[valid])), (p.x, p.y), bearing + yaw

    # ------------------------------------------------------------------ phases
    def wait_ready(self):
        self.log("Waiting for map, costmap, TF, camera and Nav2")
        self.wait_until(lambda: self.grid is not None, 60, "/map (start make mapping)")
        self.wait_until(lambda: self.costmap is not None, 60, "/global_costmap/costmap (start make nav)")
        self.wait_until(lambda: self.tf_buffer.can_transform("map", self.base_frame, Time()), 30, "map TF")
        self.wait_until(lambda: len(self.frames) > 3, 60, "camera detections (start make decode)")
        if not all(c.wait_for_server(timeout_sec=30) for c in (self.nav, self.spin_client, self.backup_client)):
            raise MissionError("Nav2 actions are not available (start make nav)")

    def move_to_view(self, goal, label, interrupt=None):
        """Rotate in place or navigate (one recovery + retry). Returns the outcome string."""
        x, y, yaw = self.robot_pose()
        if math.hypot(goal[0] - x, goal[1] - y) < 0.15:
            turn = wrap(goal[2] - yaw)
            # already facing it: near a wall Nav2's Spin refuses even a 0.01 rad turn
            if abs(turn) < 0.05 or self.rotate_by(turn):
                return "succeeded"
            res = "failed"  # the turn was refused this close to a wall: get clear, then come back
        else:
            res = self.navigate(*goal, interrupt=interrupt, label=label)
        if res not in ("succeeded", "interrupted") and self.recover():
            res = self.navigate(*goal, interrupt=interrupt, label=f"{label} (retry)")
        return res

    def read_sign(self, mid):
        """confirm_reading at a stop, aiming at the sign from where the robot really stands if needed.

        A stop may end 0.16 rad (9 deg) and some centimetres off. At 0.4 m the lens cuts a sign
        off once it is 7 deg off centre, so a robot that has arrived may still see only part of it.
        """
        timeout = self.cfg["mission"]["confirm_timeout_s"] / 2
        stamps = self.confirm_reading(mid, timeout)
        for extra_deg in (0.0, 8.0, -8.0):
            with self.lock:
                estimate = self.tracks[mid].estimate()
            if stamps is not None or estimate is None:
                break
            x, y, yaw = self.robot_pose()
            turn = wrap(math.atan2(estimate[0][1] - y, estimate[0][0] - x) + math.radians(extra_deg) - yaw)
            self.log(f"READ {self.key[mid]}: not in full view; turning {math.degrees(turn):+.0f} deg to aim at it")
            if not self.rotate_by(turn):
                self.get_logger().warning(f"READ {self.key[mid]}: the turn did not complete")
            self.stop_robot()
            stamps = self.confirm_reading(mid, timeout)
        return stamps

    def confirm_reading(self, mid, timeout=None):
        """Stamps of n consecutive fresh frames, all newer than this call, containing mid."""
        m = self.cfg["mission"]
        after = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + (m["confirm_timeout_s"] if timeout is None else timeout)
        streak, last = [], after
        while time.monotonic() < deadline:
            with self.lock:
                new = [f for f in self.frames if f.stamp_ns > last]
            for f in sorted(new, key=lambda f: f.stamp_ns):
                last = f.stamp_ns
                streak = streak + [f.stamp_ns] if mid in f.ids else []
                if len(streak) >= m["confirm_frames"]:
                    return streak
            time.sleep(0.05)
        return None

    def entrance_plan(self, mid, exclude=(), since_ns=None, marker_xy=None):
        grid, costmap, _ = self.snapshot()
        xy, facing, source, n = self.marker_geometry(mid, grid, since_ns)
        if marker_xy is not None:
            xy = np.asarray(marker_xy)
        profile = room_profile(grid, xy, facing, **settings.profile_kwargs(self.cfg))
        common = settings.view_kwargs(self.cfg, exclude)
        view = view_pose(grid, costmap, profile, **settings.door_kwargs(self.cfg), **common)
        if view is None and profile.t_door is not None:
            # no safe stop just outside the detected door: any safe stop on the sign axis
            view = view_pose(grid, costmap, replace(profile, t_door=None), **common)
        return grid, costmap, profile, view, source, n

    def observation_count(self, mid):
        with self.lock:
            return len(self.tracks[mid].observations)

    def confirm_entrance(self, mid):
        """Go to the sign's entrance pose, read 3 fresh frames there and store the pose."""
        label = self.key[mid]
        failed = []
        for trip in range(3):
            _, _, profile, view, source, n = self.entrance_plan(mid, failed)
            if view is None:
                if trip == 0:
                    # not a failed trip: wait for more observations / map, keep exploring
                    self.deferred[mid] = (self.observation_count(mid), self.stops_reached)
                    self.log(f"CONFIRM {label}: no safe entrance view yet; deferred until seen more")
                    return False
                break
            if trip == 0:
                self.confirm_attempts[mid] = self.confirm_attempts.get(mid, 0) + 1
            door = "none" if profile.t_door is None else f"{profile.t_door:.2f} m"
            self.log(f"CONFIRM {label}: sign at ({profile.marker[0]:.2f}, {profile.marker[1]:.2f}), "
                     f"facing from {source} ({n} obs), door {door} from the sign")
            self.debug_poses[f"entrance_{label}"] = view
            res = self.move_to_view(view, f"{label} entrance")
            measured = self.arrived(*view) if res == "succeeded" else None
            if measured is None:
                self.get_logger().warning(f"CONFIRM {label}: could not reach the entrance ({res})")
                failed.append(view[:2])
                continue
            self.stop_robot()
            arrived_ns = self.get_clock().now().nanoseconds
            stamps = self.read_sign(mid)
            if stamps is None:
                self.get_logger().warning(f"CONFIRM {label}: no 3 fresh frames here; trying another view")
                failed.append(view[:2])
                continue
            # refine the entrance with the still, close-range observations just taken
            _, _, profile, refined, source, n = self.entrance_plan(mid, since_ns=arrived_ns)
            self.entrances[mid] = {
                "id": mid, "label": label, "image_stamps_ns": stamps,
                "view_pose": [round(v, 3) for v in view],
                "measured_pose": [round(v, 3) for v in measured],
                "refined_view_pose": None if refined is None else [round(v, 3) for v in refined],
                "sign_xy": [round(float(v), 3) for v in profile.marker],
                "door_from_sign_m": profile.t_door, "facing_source": source}
            # its room is done: one sign per room (explore no longer looks into it)
            self.sign_axes[mid] = (profile.marker.copy(), profile.facing.copy())
            box = room_box(profile)
            if box is not None:  # the safety net never stops on this room's floor
                self.room_boxes[mid] = box
            self.log(f"ENTRANCE {label} confirmed at ({measured[0]:.2f}, {measured[1]:.2f}, "
                     f"{measured[2]:.2f}); frames {stamps}")
            return True
        self.get_logger().warning(f"CONFIRM {label}: attempt {self.confirm_attempts[mid]} failed")
        return False

    def phase_explore(self):
        m = self.cfg["mission"]
        # look around in steps; REAL pauses after each so the camera sees every heading still
        # (frames taken while turning are blurred, and on Wi-Fi the large ones get lost)
        steps = max(1, round(360.0 / float(m.get("start_spin_step_deg", 90.0))))
        pause = float(m.get("start_spin_dwell_s", 0.0))
        self.log(f"EXPLORE: spin at the start ({steps} turns of {360.0 / steps:.0f} deg"
                 f"{f', {pause:.1f} s still after each' if pause > 0 else ''})")
        for step in range(steps):
            # Nav2's Spin can abort on a transient TF extrapolation just after start-up
            if not (self.rotate_by(2 * math.pi / steps) or self.rotate_by(2 * math.pi / steps)):
                self.get_logger().warning(f"Start spin: turn {step + 1} of {steps} did not complete")
            if pause > 0:
                self.dwell(pause)
        deadline = time.monotonic() + m["search_timeout_s"]
        passes = 1 + int(m.get("extra_search_passes", 1))
        for sweep in range(passes):
            if sweep:
                if len(self.entrances) == len(self.key) or time.monotonic() > deadline:
                    break
                # the map has grown since: stops that failed (often towards a wall the LiDAR
                # had missed) and rooms given up on may be reachable now
                self.log(f"EXPLORE: pass {sweep + 1} of {passes}, still missing {self.missing_labels()}: "
                         "retrying failed stops and rooms on the current map")
                self.forget_rooms()
            self.explore_pass(deadline)
            self.revisit_seen_signs(deadline)
        missing = self.missing_labels()
        if missing and m["require_all_markers"]:
            raise MissionError(f"Exploration ended without confirming every entrance; missing {missing}")
        self.name_rooms()

    def turn_in_room(self, spot, deadline):
        """Drive to the roomiest spot of a room and turn round there in steps, standing still at
        each, until a sign is sighted. Done once per room, whatever the outcome."""
        t = self.room_turn
        x, y, _ = self.robot_pose()
        goal = (spot.x, spot.y, math.atan2(spot.y - y, spot.x - x))
        steps = max(1, round(360.0 / float(t["step_deg"])))
        self.turned_rooms.append(spot.door.key)
        record = {"pose": [round(v, 3) for v in goal], "gain": 0.0, "tier": "room-turn",
                  "confirmed": [self.key[i] for i in self.entrances], "cost": spot.cost, "looks": 0, "refused": 0}
        self.result["stops"].append(record)
        self.plan_maps.append((len(self.result["stops"]), self.snapshot()[0]))
        self.log(f"EXPLORE stop {len(self.result['stops'])}: turn round in the room behind the door at "
                 f"({spot.door.mid[0]:.2f}, {spot.door.mid[1]:.2f}), {steps} steps, cost {spot.cost}, "
                 f"confirmed {record['confirmed']}")
        res = self.move_to_view(goal, "room-turn", interrupt=self.pending_id)
        if res != "succeeded":
            if res != "interrupted":
                self.get_logger().warning(f"ROOM TURN: spot not reached ({res}); leaving this room to the safety net")
            return
        self.stops_reached += 1
        blind = 0

        def look():
            nonlocal blind
            blind += not self.look_still(float(t["dwell_s"]), int(t["min_frames"]))

        look()
        start = self.robot_pose()[2]

        def turn(k):
            return self.rotate_by(wrap(start + k * 2 * math.pi / steps - self.robot_pose()[2]))

        record["looks"], record["refused"] = turn_around(
            steps, turn, look, lambda: self.pending_id() is not None or time.monotonic() > deadline,
            int(t["max_refused"]))
        self.log(f"ROOM TURN: {record['looks']} of {steps} headings, {record['refused']} turns refused, "
                 f"{blind} without fresh frames; sighted {self.key.get(self.pending_id(), 'no new sign')}")

    def forget_rooms(self):
        """Look through every door again: a sign still missing was not read where its wall
        was marked as seen. Rooms whose sign is confirmed stay done (next_door_look)."""
        if self.room_look != "doors":
            return
        with self.lock:
            grid = self.grid
        rooms = [door.room for door in detect_doors(grid, self.door_settings)]
        with self.lock:
            for room in rooms:
                self.coverage.forget(grid, room)

    def missing_labels(self):
        return [self.key[i] for i in self.key if i not in self.entrances]

    def explore_pass(self, deadline):
        """Room looks, then safety-net views, until every sign is confirmed or nothing is left."""
        m = self.cfg["mission"]
        blacklist, inspected, exited, room_failures, failures = [], [], [], {}, 0
        looked = []       # doors really looked through (inspected also holds the ones given up)
        net_visited = []  # safety-net views taken (x, y, yaw): only the safety net skips them, door looks do not
        while len(self.entrances) < len(self.key):
            if time.monotonic() > deadline:
                self.get_logger().warning("EXPLORE: time limit reached")
                break
            mid = self.pending_id()
            if mid is not None:
                self.confirm_entrance(mid)
                continue
            if self.look_at_glimpse():
                continue
            grid, costmap, coverage = self.snapshot()
            x, y, _ = self.robot_pose()
            t0 = time.monotonic()
            signs = list(self.sign_axes.values())
            if self.room_look == "doors":
                self.debug_doors = [(d.j1, d.j2) for d in detect_doors(grid, self.door_settings)]
                boxes = list(self.room_boxes.values())
                room = next_door_look(coverage, grid, costmap, (x, y), self.door_settings, inspected, blacklist,
                                      signs, boxes, exited)
                if room is not None and room.kind == "exit" and room_unfinished(
                        coverage, grid, costmap, (x, y), self.door_settings, net_visited, blacklist, signs, boxes):
                    room = None  # the safety net goes on from here
            else:
                room = next_room_look(coverage, grid, costmap, (x, y), inspected, blacklist, signs)
            kind = getattr(room, "kind", "room")
            if (room is None or kind == "exit") and any(
                    self.observation_count(i) and not self.confirmed(i) and i not in self.revisited
                    for i in self.key):
                # no door left to look through: first go back for signs already seen but not
                # confirmed (once each, and before leaving the room one was just seen in),
                # then search for the rest with the safety net
                self.log("EXPLORE: no door left; revisiting seen signs before the safety net")
                self.revisit_seen_signs(deadline)
                continue
            if self.room_look == "doors" and self.room_turn.get("enabled") and (room is None or kind == "exit"):
                spot = next_room_turn(grid, costmap, (x, y), self.door_settings, self.turned_rooms, signs,
                                      list(self.room_boxes.values()), int(self.room_turn["max_cost"]))
                if spot is not None:
                    self.turn_in_room(spot, deadline)
                    continue
            if room is not None:
                goal, gain, tier = (room.x, room.y, room.yaw), room.gain, kind
            else:
                # a room looked into through its door is only searched further from inside
                done = (looked_rooms(coverage, grid, costmap, (x, y), self.door_settings, looked)
                        if self.room_look == "doors" else None)
                nxt = coverage.next_view(grid, costmap, (x, y), blacklist, mode="all", signs=signs, visited=net_visited,
                                         room_boxes=list(self.room_boxes.values()), looked=done)
                if nxt is None:
                    self.log("EXPLORE: no stop left that would show enough unseen wall")
                    break
                goal, gain, tier = nxt[:3], nxt[3], f"safety-net/{nxt[5]}"
            confirmed = [self.key[i] for i in self.entrances]
            stop = {"pose": [round(v, 3) for v in goal], "gain": round(gain, 1),
                    "tier": tier, "confirmed": confirmed, "plan_s": round(time.monotonic() - t0, 2),
                    "doors_found": len(self.debug_doors)}
            if room is not None and kind != "room":
                d = room.door
                stop["door"] = {"j1": [round(float(v), 3) for v in d.j1], "j2": [round(float(v), 3) for v in d.j2],
                                "width": round(d.width, 3), "room_area": round(d.room_area, 3), "side": d.side}
            self.result["stops"].append(stop)
            self.plan_maps.append((len(self.result["stops"]), grid))
            if room is None:
                what = "safety-net view"
            elif kind == "room":
                what = f"look into room at ({room.centroid[0]:.2f}, {room.centroid[1]:.2f})"
            else:
                door = room.door
                what = (f"{'look through' if kind == 'door' else 'leave the room by'} door at "
                        f"({door.mid[0]:.2f}, {door.mid[1]:.2f}), {door.width:.2f} m wide, room side {door.side}")
            self.log(f"EXPLORE stop {len(self.result['stops'])}: {what}, gain {gain:.0f}, "
                     f"confirmed {confirmed}")
            res = self.move_to_view(goal, tier, interrupt=self.pending_id)
            if res == "interrupted":
                sighted = self.pending_id()
                self.log(f"EXPLORE: {self.key.get(sighted, 'a sign')} sighted; going to its entrance")
                continue
            if res != "succeeded":
                blacklist.append(goal[:2])
                failures += 1
                if room is not None:
                    key = room.centroid
                    room_failures[key] = room_failures.get(key, 0) + 1
                    if room_failures[key] >= 2:
                        (exited if kind == "exit" else inspected).append(key)
                self.get_logger().warning(f"EXPLORE: stop failed ({res}); {failures} in a row")
                if failures >= m["max_failed_goals"]:
                    break
                continue
            failures = 0
            self.stops_reached += 1
            if room is not None:
                (exited if kind == "exit" else inspected).append(room.centroid)
                if kind == "door":
                    looked.append(room.centroid)
            else:
                # a safety-net view (place and heading) is used once: if the camera is too close to the wall to mark
                # it as seen, its gain never drops and the same stop would be chosen forever.
                # Kept apart from the failed-goal blacklist, which door looks also obey: a door
                # found later whose view lies near this stop must still be looked through.
                net_visited.append(goal[:3])
            self.dwell()

    def revisit_seen_signs(self, deadline):
        """Before giving up: go back for each sign seen but not confirmed.

        A sign seen once, from far or at an angle, is deferred until seen ten more times
        from the next exploration stop, and one whose entrance trips failed is not tried
        again; if exploration then runs out of stops, it was lost although the camera had
        found it. Here it gets one more entrance attempt, and if there is still no safe
        entrance view, the robot first goes to look at it from in front (sign_look_pose)
        to see it closer and map the floor in front of it, then tries the entrance again.
        """
        limit = self.cfg["mission"]["max_confirm_attempts"]
        for mid in sorted(self.key, key=lambda i: -self.observation_count(i)):
            if self.confirmed(mid) or self.observation_count(mid) == 0 or time.monotonic() > deadline:
                continue
            label = self.key[mid]
            self.revisited.add(mid)
            self.log(f"REVISIT {label}: seen {self.observation_count(mid)} times but not confirmed; going back")
            for look in (False, True):
                if look:
                    pose = self.sign_look_pose(mid)
                    if pose is None:
                        self.get_logger().warning(f"REVISIT {label}: no reachable spot in front of the sign")
                        break
                    self.log(f"REVISIT {label}: looking at it from in front")
                    if self.move_to_view(pose, f"{label} look") != "succeeded":
                        self.get_logger().warning(f"REVISIT {label}: could not get in front of the sign")
                        break
                    self.dwell()
                self.deferred.pop(mid, None)
                self.confirm_attempts[mid] = min(self.confirm_attempts.get(mid, 0), limit - 1)
                if self.confirm_entrance(mid):
                    break
                if look and self.confirm_from_look(mid, pose):
                    break

    def confirm_from_look(self, mid, pose):
        """Last resort for a sign with no entrance view (not on the wall facing a room's door):
        read 3 fresh frames from the head-on look pose and store that pose as its entrance.

        The robot normally still stands there (Nav2 stops within 0.08 m and 0.15 rad), so it
        reads at once: re-sending the goal there means a Spin for the small heading error,
        which a cramped spot by a wall rejects. It drives back only if it has moved away."""
        label = self.key[mid]
        x, y, yaw = self.robot_pose()
        mission = self.cfg["mission"]
        if (math.hypot(pose[0] - x, pose[1] - y) > mission["position_tolerance_m"]
                or abs(wrap(yaw - pose[2])) > mission["heading_tolerance_rad"]):
            if self.move_to_view(pose, f"{label} look") != "succeeded":
                self.get_logger().warning(f"REVISIT {label}: could not get back to the look pose")
                return False
        self.stop_robot()
        measured = self.arrived(*pose)
        if measured is None:
            return False
        stamps = self.read_sign(mid)
        if stamps is None:
            self.get_logger().warning(f"REVISIT {label}: no 3 fresh frames at the look pose")
            return False
        grid, _, _ = self.snapshot()
        try:
            xy, facing, source, _ = self.marker_geometry(mid, grid)
        except MissionError:
            return False
        self.entrances[mid] = {
            "id": mid, "label": label, "image_stamps_ns": stamps, "kind": "look",
            "view_pose": [round(v, 3) for v in pose],
            "measured_pose": [round(v, 3) for v in measured],
            "refined_view_pose": None,
            "sign_xy": [round(float(v), 3) for v in xy],
            "door_from_sign_m": None, "facing_source": source}
        self.sign_axes[mid] = (np.array(xy, dtype=float), np.array(facing, dtype=float))
        self.log(f"ENTRANCE {label} confirmed from the look pose ({measured[0]:.2f}, {measured[1]:.2f}, "
                 f"{measured[2]:.2f}), no door view; frames {stamps}")
        return True

    def sign_look_pose(self, mid, geometry=None):
        """A reachable pose facing a sign from in front of it, with a clear line of sight.

        Tries distances along the sign's facing first, then within the incidence limit on either side.
        The pose must be passable in the global costmap (the A* accepts it), 4-connected to
        the robot, and see the sign over mapped free floor (an unmapped cell may be a wall the
        LiDAR has not seen). geometry: (xy, facing) to use instead of the sign's estimate.
        """
        grid, costmap, _ = self.snapshot()
        if grid is None or costmap is None:
            return None
        try:
            xy, facing = geometry or self.marker_geometry(mid, grid)[:2]
        except MissionError:
            return None
        x, y, _ = self.robot_pose()
        reach = reachable_mask(costmap, x, y)
        base = math.atan2(facing[1], facing[0])
        distances, offsets = settings.revisit_samples(self.cfg["coverage"])
        for off in offsets:
            for d in distances:
                a = base + math.radians(off)
                px, py = xy[0] + d * math.cos(a), xy[1] + d * math.sin(a)
                ix, iy = costmap.to_cell(px, py)
                if not (costmap.inside(ix, iy) and reach[int(iy), int(ix)]):
                    continue
                if not line_of_sight(grid, (px, py), (float(xy[0]), float(xy[1])), unknown_blocks=True):
                    continue
                return px, py, math.atan2(xy[1] - py, xy[0] - px)
        return None

    def name_rooms(self):
        """room_1..3 = left to right as seen by someone facing the signs (for the record).

        Uses the signs' own facing, not the start heading, so the names do not depend
        on where or which way the robot was spawned.
        """
        signs = {mid: (self.entrances[mid]["sign_xy"], self.sign_axes[mid][1]) for mid in self.entrances}
        for k, mid in enumerate(rooms_left_to_right(signs)):
            self.entrances[mid]["room"] = f"room_{k + 1}"
        self.result["entrances"] = {e["label"]: e for e in self.entrances.values()}
        self.log("EXPLORE done: " + ", ".join(
            f"{e['room']}={e['label']}" for e in sorted(self.entrances.values(), key=lambda e: e["room"])))

    def phase_park(self):
        matches = [mid for mid, e in self.entrances.items() if e["label"] == self.target_fruit]
        if len(matches) != 1:
            raise MissionError(f"Expected exactly one room with {self.target_fruit}, found {len(matches)}")
        mid = matches[0]
        entrance = self.entrances[mid]
        room = entrance["room"]
        view = tuple(entrance["refined_view_pose"] or entrance["view_pose"])
        self.log(f"PARK: {self.target_fruit} is in {room}; going to its entrance")
        x, y, yaw = self.robot_pose()
        if math.hypot(x - view[0], y - view[1]) > 0.15 or abs(wrap(yaw - view[2])) > 0.2:
            try:
                self.go(view, f"{room} entrance")
            except MissionError:
                # a look pose by a wall can turn blocked as the map fills in: plan a fresh one
                fresh = self.sign_look_pose(mid) if entrance.get("kind") == "look" else None
                if fresh is None:
                    raise
                self.log(f"PARK: the look pose is now blocked; using ({fresh[0]:.2f}, {fresh[1]:.2f})")
                view = fresh
                self.go(view, f"{room} look")
        self.stop_robot()
        arrived_ns = self.get_clock().now().nanoseconds
        stamps = self.read_sign(mid)  # camera: the right sign is in front of us
        if stamps is None:
            raise MissionError(f"PARK: cannot re-read {self.target_fruit} at the {room} entrance")
        self.dwell()  # still frames for PnP; the LiDAR maps the room interior

        # camera gives the sign bearing and identity, the live LiDAR gives the range
        grid, _, _ = self.snapshot()
        cam_xy, facing, source, _ = self.marker_geometry(mid, grid, since_ns=arrived_ns)
        fused_xy, lidar = cam_xy, None
        measured_range = self.lidar_range_towards(cam_xy, self.cfg["park"]["lidar_half_width_deg"])
        if measured_range is not None:
            rng, origin, bearing = measured_range
            cam_range = math.hypot(cam_xy[0] - origin[0], cam_xy[1] - origin[1])
            lidar = {"lidar_range_m": round(rng, 3), "camera_range_m": round(cam_range, 3)}
            lidar_xy = np.array([origin[0] + rng * math.cos(bearing), origin[1] + rng * math.sin(bearing)])
            radius = self.cfg["park"]["on_wall_m"]
            if abs(rng - cam_range) <= self.cfg["park"]["lidar_agree_m"]:
                fused_xy = lidar_xy
            elif on_wall(grid, *lidar_xy, radius) and grid.is_free(*cam_xy):
                # the sign hangs on a wall: the LiDAR return is on the mapped wall, while the
                # camera put it on open floor (PnP ranges scale with an uncalibrated focal length)
                fused_xy, lidar["used"] = lidar_xy, "lidar_on_wall"
                self.get_logger().warning(f"PARK: LiDAR {rng:.2f} m and camera {cam_range:.2f} m disagree; "
                                          "using the LiDAR range (its return is on the mapped wall)")
            else:
                self.get_logger().warning(f"PARK: LiDAR {rng:.2f} m and camera {cam_range:.2f} m disagree; "
                                          "keeping the camera position")
        grid, costmap, profile, _, _, _ = self.entrance_plan(mid, since_ns=arrived_ns, marker_xy=fused_xy)
        # park_pose keeps the stop min_from_view from an entrance view outside the door; a look
        # pose stands in front of the sign, where the parking stop belongs, so it is not passed
        keep_from = None if entrance.get("kind") == "look" else view
        kw = settings.park_kwargs(self.cfg)
        park, method = park_pose(grid, costmap, profile, keep_from, **kw)
        if park is None:
            # a shallow corner or a 0.5 m room: the fallback stop back_clearance from the sign,
            # and no side margin beyond the costmap's, which keeps the body off the walls
            self.log(f"PARK: no stop with the usual margins in {room}; relaxing them")
            park, method = park_pose(grid, costmap, profile, keep_from, **{
                **kw, "side_clearance": 0.0,
                "fallback_from_wall": min(kw["back_clearance"], kw["fallback_from_wall"])})
        if park is None:
            raise MissionError(f"No safe parking pose inside {room}")
        self.debug_poses["park"] = park
        door = "none" if profile.t_door is None else f"{profile.t_door:.2f} m"
        self.log(f"PARK {room}: sign {lidar or 'camera only'}, door {door} from the sign; "
                 f"parking at ({park[0]:.2f}, {park[1]:.2f}, {park[2]:.2f}) by {method}")
        measured = self.go(park, f"{room} parking")
        self.stop_robot()
        self.result["park"] = {"room": room, "fruit": self.target_fruit, "entrance_check_stamps_ns": stamps,
                               "sensor_check": lidar, "pose": [round(v, 3) for v in park],
                               "method": method, "measured_pose": [round(v, 3) for v in measured]}
        self.log(f"PARKED in {room} at ({measured[0]:.2f}, {measured[1]:.2f}, {measured[2]:.2f})")
        return room

    def run(self):
        self.wait_ready()
        self.result["start_pose"] = [round(v, 3) for v in self.robot_pose()]
        self.result["config_file"] = self.config_file.name
        if self.get_parameter("use_sim_time").value:
            self.result["arena"] = self.arena
            if spawn := read_spawn_record():
                self.result["sim_spawn"] = spawn  # where the SIM launch put the robot (arena frame)
                if spawn.get("arena", "practice") != self.arena:
                    raise MissionError(f"The SIM runs ARENA={spawn.get('arena', 'practice')}, "
                                       f"but blind search was given ARENA={self.arena}")
        self.result["target_fruit"] = self.target_fruit
        t0 = time.monotonic()
        self.phase_explore()
        self.result["explore_s"] = round(time.monotonic() - t0, 1)
        room = self.phase_park()
        self.result["total_s"] = round(time.monotonic() - t0, 1)
        return room

    # ------------------------------------------------------------------ output
    def save_result(self, status):
        self.result["status"] = status
        with self.lock:
            self.result["markers"] = {
                self.key[mid]: {"id": mid, "xy": [round(float(v), 3) for v in est[0]], "observations": est[3]}
                for mid, track in self.tracks.items() if (est := track.estimate()) is not None}
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        path = out / time.strftime("blind_%Y%m%d_%H%M%S.json")
        path.write_text(json.dumps(self.result, indent=2))
        if self.plan_maps:  # the map each stop was planned on, to replay door detection offline
            np.savez_compressed(path.with_suffix(".maps.npz"), **{
                f"stop{k}": g.data for k, g in self.plan_maps},
                **{f"stop{k}_origin": np.array([g.origin_x, g.origin_y, g.resolution]) for k, g in self.plan_maps})
        self.log(f"Result written to {path}")

    def publish_debug(self):
        stamp = self.get_clock().now().to_msg()
        markers = MarkerArray()

        def base(ns, k, kind):
            m = Marker()
            m.header.frame_id, m.header.stamp, m.ns, m.id, m.type = "map", stamp, ns, k, kind
            m.pose.orientation.w = 1.0
            m.color.a = 1.0
            return m

        with self.lock:
            estimates = {mid: t.estimate() for mid, t in self.tracks.items()}
            seen = list(self.coverage.seen)
        for k, (mid, est) in enumerate(estimates.items()):
            if est is None:
                continue
            s = base("signs", k, Marker.SPHERE)
            s.pose.position.x, s.pose.position.y, s.pose.position.z = float(est[0][0]), float(est[0][1]), 0.2
            s.scale.x = s.scale.y = s.scale.z = 0.15
            s.color.r, s.color.g = (0.1, 0.9) if self.confirmed(mid) else (1.0, 0.5)
            text = base("labels", k, Marker.TEXT_VIEW_FACING)
            text.pose = s.pose
            text.pose.position.z = 0.5
            text.scale.z = 0.2
            text.color.r = text.color.g = text.color.b = 1.0
            text.text = f"{mid}:{self.key[mid]}"
            markers.markers += [s, text]
        for k, (name, (x, y, yaw)) in enumerate(self.debug_poses.items()):
            a = base("poses", k, Marker.ARROW)
            a.pose.position.x, a.pose.position.y = float(x), float(y)
            a.pose.orientation.z, a.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            a.scale.x, a.scale.y, a.scale.z = 0.4, 0.06, 0.06
            a.color.b = 1.0 if name == "goal" else 0.2
            a.color.r = 1.0 if name == "park" else 0.2
            a.color.g = 1.0 if name.startswith("view") else 0.2
            markers.markers.append(a)
        doors = base("doors", 0, Marker.LINE_LIST)
        doors.scale.x = 0.03
        doors.color.r, doors.color.g, doors.color.b = 0.9, 0.1, 0.1
        doors.points = [Point(x=float(p[0]), y=float(p[1]), z=0.05) for j1, j2 in self.debug_doors for p in (j1, j2)]
        markers.markers.append(doors)
        cells = base("camera_coverage", 0, Marker.CUBE_LIST)
        cells.scale.x = cells.scale.y = 0.05
        cells.scale.z = 0.02
        cells.color.r, cells.color.g, cells.color.b, cells.color.a = 1.0, 0.8, 0.0, 0.6
        cells.points = [Point(x=(kx + 0.5) * 0.05, y=(ky + 0.5) * 0.05, z=0.01) for kx, ky in seen]
        markers.markers.append(cells)
        self.debug_pub.publish(markers)


def main():
    parser = argparse.ArgumentParser(description="Lab 7 blind search")
    parser.add_argument("--arena", default=os.environ.get("ARENA", ""), help="SIM arena: practice or real")
    parser.add_argument("--config", default="",
                        help="settings file (default: the arena's, blind/config.yaml or blind/config_real.yaml)")
    args = parser.parse_args(remove_ros_args(sys.argv)[1:])
    arena = arena_name(args.arena)
    config_file = settings.config_path(arena, args.config)
    cfg = settings.load(config_file)
    # rclpy's own SIGINT handler shuts the context down before KeyboardInterrupt reaches
    # us, so stop_robot() could neither cancel the Nav2 goal nor publish a zero Twist
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = BlindSearch(cfg, arena, config_file)
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    status = 1
    try:
        room = node.run()
        node.log(f"MISSION COMPLETE: parked in {room}")
        status = 0
    except (MissionError, TransformException) as error:
        node.get_logger().error(f"MISSION STOPPED: {error}")
        node.stop_robot()
    except KeyboardInterrupt:
        node.stop_robot()
    finally:
        node.save_result("complete" if status == 0 else "stopped")
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        rclpy.try_shutdown()
    sys.exit(status)


if __name__ == "__main__":
    main()
