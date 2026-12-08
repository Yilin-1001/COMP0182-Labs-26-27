"""Your known-location ArUco mission for Lab 7."""

import math
import time

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose
import rclpy  # call rclpy.spin_* through the module so the check can patch it
from rclpy.time import Time
from tf2_ros import TransformException

from mission.node import MapPose, MissionNode


class AutonomousSearch(MissionNode):
    def navigate_to(self, pose: MapPose) -> None:
        """Send a goal and return only after verifying arrival.

        ``pose`` gives the map x, y and heading in metres and radians. Use
        ``self.action`` and the ROS clock. Bound the action wait by
        ``self.goal_timeout_s`` and request cancellation if an accepted goal
        times out. Raise RuntimeError on failure or TimeoutError on a timeout.

        After action success, use ``self.tf_buffer`` to verify the pose in
        ``map`` for ``self.base_frame``. Allow up to ``self.arrival_timeout_s``
        for TF to settle. Compare both position and wrapped heading against
        the supplied tolerances and raise RuntimeError if arrival cannot be verified.
        """
        x, y, yaw = pose

        # todo: build a stamped map goal and send it with its heading
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = "map"
        # stamp with the ROS clock (sim time in SIM, wall time on the robot)
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.position.z = 0.0
        # a pure rotation about z (yaw) as a unit quaternion: x = y = 0,
        # z = sin(yaw / 2), w = cos(yaw / 2)
        goal.pose.pose.orientation.x = 0.0
        goal.pose.pose.orientation.y = 0.0
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

        if not self.action.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("Nav2 navigate_to_pose action server is not available. Start make nav.")

        self.get_logger().info(f"Navigating to x={x:.2f}, y={y:.2f}, yaw={yaw:.2f}")
        send_future = self.action.send_goal_async(goal)

        # todo: check acceptance and completion, and cancel on timeout
        # always wait with a finite timeout so a stuck Nav2 cannot hang the mission
        rclpy.spin_until_future_complete(self, send_future, timeout_sec=self.goal_timeout_s)
        if not send_future.done():
            raise TimeoutError("Nav2 did not answer the goal request in time")
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            # a rejected goal has no result to wait for
            raise RuntimeError(f"Nav2 rejected the goal ({x:.2f}, {y:.2f}, {yaw:.2f})")

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=self.goal_timeout_s)
        if not result_future.done():
            # the goal was accepted but never finished: ask Nav2 to cancel it
            # so the robot does not keep driving after we give up
            cancel_future = goal_handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=5.0)
            raise TimeoutError(
                f"Navigation did not finish within {self.goal_timeout_s:g}s; goal cancelled")

        status = result_future.result().status
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"Nav2 did not succeed (goal status {status})")

        # todo: compare the measured TF position and heading with the goal
        # Nav2 reporting success is not enough: check where the robot really is.
        # TF may need a moment to settle, so retry until arrival_timeout_s.
        deadline = time.monotonic() + self.arrival_timeout_s
        problem = "no map -> base_footprint transform received"
        while True:
            try:
                # Time() = "latest available transform"
                transform = self.tf_buffer.lookup_transform("map", self.base_frame, Time())
                measured_x = transform.transform.translation.x
                measured_y = transform.transform.translation.y
                q = transform.transform.rotation
                # yaw from a quaternion (general formula, valid for any rotation)
                measured_yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

                distance = math.hypot(measured_x - x, measured_y - y)
                # math.remainder wraps the difference into [-pi, pi], so that
                # e.g. +3.04 rad and -3.04 rad count as 0.2 rad apart, not 6.08
                heading_error = abs(math.remainder(measured_yaw - yaw, math.tau))

                if (distance <= self.position_tolerance_m
                        and heading_error <= self.heading_tolerance_rad):
                    self.get_logger().info(
                        f"Arrived: measured x={measured_x:.2f}, y={measured_y:.2f}, "
                        f"yaw={measured_yaw:.2f} (error {distance:.2f} m, {heading_error:.2f} rad)")
                    return
                problem = (f"robot is {distance:.2f} m and {heading_error:.2f} rad from the goal "
                           f"(tolerance {self.position_tolerance_m} m, "
                           f"{self.heading_tolerance_rad} rad)")
            except TransformException as error:
                problem = f"TF lookup failed: {error}"

            if time.monotonic() >= deadline:
                raise RuntimeError(f"Arrival could not be verified: {problem}")
            # spin so the TF listener can receive new transforms, then retry
            rclpy.spin_once(self, timeout_sec=0.05)

    def run_mission(self) -> str:
        """Read each room's sign in ``self.visit_order``, then park.

        Use ``self.view_poses`` and ``self.goal_poses``, both keyed by room.
        After each verified view stop, call ``self.marker_reader.read_marker()``
        for the ID, label and source timestamp. Raise RuntimeError on an
        unreadable sign or if the three readings fail to identify exactly one
        room with ``self.target_fruit``.

        Return the selected room key after verified arrival at its parking goal.
        """
        # todo: visit each view pose, verify arrival and record its fresh reading
        readings = {}  # room key -> (marker ID, fruit label, image stamp in ns)
        for room in self.visit_order:
            self.get_logger().info(f"Going to the {room} view pose")
            # navigate_to raises on any failure, which stops the whole mission
            self.navigate_to(self.view_poses[room])

            # read only AFTER verified arrival, so the images come from this stop
            reading = self.marker_reader.read_marker()
            if reading is None:
                raise RuntimeError(f"Could not read a fresh, consistent sign in {room}")
            marker_id, label, stamp_ns = reading
            readings[room] = reading
            self.get_logger().info(
                f"{room}: marker {marker_id} = {label} (image stamp {stamp_ns} ns)")

        # todo: find the unique matching sign after reading all three
        # decide from what the camera saw; nothing about rooms is hard-coded,
        # so this still works when the coursework moves the signs
        matches = [room for room, (_, label, _) in readings.items()
                   if label == self.target_fruit]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected exactly one room with {self.target_fruit}, found {matches or 'none'}: "
                f"{ {room: label for room, (_, label, _) in readings.items()} }")
        target_room = matches[0]
        self.get_logger().info(f"{self.target_fruit} is in {target_room}; parking there")

        # todo: navigate to the selected room's parking goal and verify arrival
        self.navigate_to(self.goal_poses[target_room])
        return target_room
