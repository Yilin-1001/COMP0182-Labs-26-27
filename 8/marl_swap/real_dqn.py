"""Supervised, wall-clock FollowPath execution for the two- or three-robot DQN swap."""
import math
import time

from marl_swap import ros2_executor as rx
from marl_swap.manual_swap import age_problem, running_problem

# The executor's 516 s assumes the Gazebo speeds. At 0.06 m/s a step takes 12-14 s and a
# three-robot swap 20-30 steps, so allow a whole 15 min arena slot.
EPISODE_LIMIT_S = 900.0
RECORDER = "rosbag2_recorder"  # bags/record.py also subscribes to cmd_vel; it is not a robot


def checked_velocity(linear, angular):
    if not math.isfinite(linear) or not math.isfinite(angular):
        raise RuntimeError("Non-finite velocity")
    if not -1e-6 <= linear <= 0.060001 or abs(angular) > 0.300001:
        raise RuntimeError("Velocity outside hardware limits")
    return max(0., min(linear, 0.06)), max(-0.3, min(angular, 0.3))


class HardwareIO(rx.RosIO):
    hardware_dqn = True

    def init_options(self):
        # Keep ROS alive through the stop sequence on Ctrl+C.
        from rclpy.signals import SignalHandlerOptions
        return {"signal_handler_options": SignalHandlerOptions.NO}

    def __init__(self, grid, names, real_names):
        super().__init__(grid, names, sensor_only=True, dry_run=True, real_names=real_names)
        self.outputs = {}
        self.samples = {}

    def check_idle(self):
        for ns in self.robots.values():
            for key in ("cmd_vel", "cmd_vel_nav", "cmd_vel_smoothed", "dqn_checked_vel"):
                if self.node.count_publishers(f"/{ns}/{key}"):
                    raise RuntimeError(f"Already controlled: /{ns}/{key}")

    def connect(self, poses):
        from geometry_msgs.msg import Twist
        from rclpy.action import ActionClient

        self.poses = poses
        self.Twist = Twist
        for name, ns in self.robots.items():
            self.clients[name] = ActionClient(self.node, self.FollowPath, f"/{ns}/follow_path")
            self.node.create_subscription(Twist, f"/{ns}/dqn_checked_vel",
                lambda m, n=name: self.samples.update({n: (time.monotonic(), m)}), 1)
            self.node.create_subscription(Twist, f"/{ns}/cmd_vel_smoothed",
                lambda m, n=name: self.cm[n].update({"in": m.linear.x}), 1)

    def validate(self, armed):
        now = self.now()
        if not self.poses.map_ok or self.node.count_publishers("/map") != 1 or self.node.count_publishers("/clock"):
            raise RuntimeError("Map or clock changed")
        for name, ns in self.robots.items():
            for key in ("scan", "odom", "amcl_pose", "cmd_vel_nav", "cmd_vel_smoothed", "dqn_checked_vel", "cmd_vel"):
                expected = int(armed) if key == "cmd_vel" else 1
                if self.node.count_publishers(f"/{ns}/{key}") != expected:
                    raise RuntimeError(f"Unexpected publisher count on /{ns}/{key}")
            if all(e.node_name == RECORDER for e in self.node.get_subscriptions_info_by_topic(f"/{ns}/cmd_vel")):
                raise RuntimeError(f"{ns}: velocity subscriber missing")
            history = self.poses.history[name]
            stamp, _, _, variance = history[-1]
            scan_age, amcl_age = now - self.poses.scan_stamp[name], now - stamp
            problem = age_problem(scan_age, amcl_age) or running_problem(history)
            if problem:
                raise RuntimeError(f"{ns}: {problem} (scan_age={scan_age:.3f}s, "
                                   f"amcl_age={amcl_age:.3f}s, variance={variance})")

    def forward(self, controller):
        for name, output in self.outputs.items():
            msg = self.Twist()
            sample = self.samples.get(name)
            if (controller.core.robots[name].status == rx.Status.IN_TRANSIT
                    and self.handles[name] is not None and sample
                    and time.monotonic() - sample[0] < 0.15):
                cmd = sample[1]
                msg.linear.x, msg.angular.z = checked_velocity(cmd.linear.x, cmd.angular.z)
            self.cm[name].update(out=msg.linear.x, out_w=msg.angular.z)
            output.publish(msg)

    def halt(self):
        for name in self.robots:
            self.goal_seq[name] += 1
        for output in self.outputs.values():
            output.publish(self.Twist())
        if not self.dry_run:
            self.apply([rx.Command("cancel_all")])
        until = time.monotonic() + 0.6
        while time.monotonic() < until:
            for output in self.outputs.values():
                output.publish(self.Twist())
            self.rclpy.spin_once(self.node, timeout_sec=0.02)

    def run(self, controller, report):
        try:
            self.validate(False)
            for name, ns in self.robots.items():
                self.outputs[name] = self.node.create_publisher(self.Twist, f"/{ns}/cmd_vel", 1)
            self.wait_ready(timeout=5, warmup_s=0.6)
            scenario, _ = self.poses.snapshot()
            if scenario.starts != controller.scenario.starts:
                raise RuntimeError("Start cells changed after GO")
            self.samples.clear()
            self.dry_run = False
            next_step = time.monotonic()
            while not controller.done:
                self.rclpy.spin_once(self.node, timeout_sec=0.01)
                now = time.monotonic()
                if now < next_step:
                    continue
                if now - next_step > 0.25:
                    raise RuntimeError("Control loop stalled")
                next_step = now + 1 / rx.LOOP_HZ
                self.validate(True)
                obs = self.observe()
                for name, state in obs.items():
                    if state.nav not in (None, "succeeded"):
                        raise RuntimeError(f"{name}: FollowPath {state.nav}")
                commands = controller.step(self.now(), obs)
                report.observe(controller, obs)
                if controller.done:
                    break
                for command in commands:
                    if command.kind == "follow":
                        self.handles[command.robot] = None
                        self.samples.pop(command.robot, None)
                self.apply(commands)
                self.forward(controller)
        except (RuntimeError, ValueError, KeyboardInterrupt) as error:
            reason = str(error) or "Operator interrupt"
            print(f"Stopping all robots: {reason}", flush=True)
            controller._estop(reason)
        finally:
            self.halt()
