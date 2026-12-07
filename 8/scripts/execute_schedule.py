"""Lab 8 extension: make both SIM robots follow results/schedule.json.

Strategy: lock-step execution of the CBS schedule.

* Each logical step t becomes, for every robot whose cell changes at t, one
  short Nav2 FollowPath goal from the centre of cell path[t-1] to the centre
  of cell path[t]. A robot whose cell repeats (a planned wait) gets no goal.
* Step t+1 only starts after EVERY robot that moved at step t has reported
  success *and* is measured (TF) within tolerance of its target cell. This is
  a barrier: the robots are always at the same logical step, so the pairs of
  positions CBS checked for clearance are the only ones that can happen.
* Delays are therefore handled automatically: if one robot is late, the
  others finish their own segment and hold at the barrier until it arrives.
  Use --delay to inject such a delay and watch the other robot wait.
* Safety (inherited from dispatch.py): stale TF/odometry or live separation
  below the footprint diameter raises an error; all goals are cancelled.

Run from the Lab 8 folder after make sim / localise / nav (and rviz):

    python3 scripts/execute_schedule.py
    python3 scripts/execute_schedule.py --delay B:4:10
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))  # for `exercises.*` used by planning_case

import rclpy  # noqa: E402
from action_msgs.msg import GoalStatus  # noqa: E402
from dispatch import Demonstration  # noqa: E402
from nav2_msgs.action import FollowPath  # noqa: E402
from planning_case import load_case  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from schedule_io import read_schedule  # noqa: E402

from exercises.supplied.paths import position_at  # noqa: E402

ARRIVAL_TOLERANCE_M = 0.15   # TF check after each segment (goal checker uses 0.10)
STEP_TIMEOUT_S = 90.0        # sim seconds allowed for one logical step


def parse_delay(text):
    """'B:4:10' -> (('B', 4), 10.0): B waits 10 sim-seconds before its step 4."""
    try:
        robot, step, seconds = text.split(":")
        return (robot.upper(), int(step)), float(seconds)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use ROBOT:STEP:SECONDS, e.g. B:4:10") from error


class ScheduleExecutor(Demonstration):
    """Reuse the supplied dispatch.py helpers; replace what is executed."""

    def __init__(self, schedule_file, delays):
        super().__init__("concurrent")  # loads helpers; routes replaced below
        case = load_case()
        self.cells = read_schedule(schedule_file, case)  # validates the plan
        self.grid = case.grid
        self.horizon = max(len(path) for path in self.cells.values())
        # metre waypoints, one per logical step (used by preflight/endpoints)
        self.paths = {
            key: [self.grid.cell_to_map(cell) for cell in path]
            for key, path in self.cells.items()
        }
        self.delays = delays
        self.min_separation = math.inf
        self.waits_for_others = 0

    # ---------------------------------------------------------------- helpers
    def sim_now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def check_motion(self):
        """Supplied safety check, plus the closest approach for the report."""
        positions = self.positions()
        if positions is not None:
            self.min_separation = min(
                self.min_separation, math.dist(positions["A"], positions["B"])
            )
        super().check_motion()

    def spin_monitored(self):
        rclpy.spin_once(self, timeout_sec=0.05)
        self.collect_goals()
        self.check_motion()

    def sleep_monitored(self, seconds):
        """Hold still (sim time) while still checking clearance and feedback."""
        end = self.sim_now() + seconds
        while rclpy.ok() and self.sim_now() < end:
            self.spin_monitored()

    # ------------------------------------------------------------- execution
    def execute_step(self, step):
        moves = {}
        for key, path in self.cells.items():
            before, after = position_at(path, step - 1), position_at(path, step)
            if before != after:
                moves[key] = (before, after)
        waiting = sorted(set(self.cells) - set(moves))
        summary = ", ".join(f"{k} {a}->{b}" for k, (a, b) in sorted(moves.items()))
        if waiting:
            summary += ("; " if summary else "") + f"{', '.join(waiting)} wait"
        self.get_logger().info(f"Step {step}/{self.horizon - 1}: {summary}")
        if not moves:
            return  # everyone waits: a logical step needs no physical time

        start = self.sim_now()
        release = {
            key: start + self.delays.get((key, step), 0.0) for key in moves
        }
        for key in moves:
            if release[key] > start:
                self.get_logger().warn(
                    f"  injected delay: {key} holds {release[key] - start:.1f} s"
                )
        sent, results, done = {}, {}, set()
        reported_waiting = set()
        deadline = max(release.values()) + STEP_TIMEOUT_S

        while rclpy.ok():
            self.spin_monitored()
            now = self.sim_now()
            # 1. send each robot's segment once its (possibly delayed) release time comes
            for key, (before, after) in moves.items():
                if key not in sent and now >= release[key]:
                    goal = FollowPath.Goal()
                    goal.path = self.path(
                        [self.grid.cell_to_map(before), self.grid.cell_to_map(after)]
                    )
                    goal.controller_id = "FollowPath"
                    goal.goal_checker_id = "goal_checker"
                    future = self.path_clients[key].send_goal_async(goal)
                    self.pending.append(future)
                    sent[key] = future
            # 2. turn accepted goals into result futures
            for key, future in sent.items():
                if key in results or not future.done():
                    continue
                handle = future.result()
                if handle is None or not handle.accepted:
                    raise RuntimeError(f"{key}: FollowPath goal rejected at step {step}")
                results[key] = handle.get_result_async()
            # 3. collect finished segments and verify arrival with TF
            for key, future in results.items():
                if key in done or not future.done():
                    continue
                if future.result().status != GoalStatus.STATUS_SUCCEEDED:
                    raise RuntimeError(f"{key}: FollowPath failed at step {step}")
                self.check_arrival(key, moves[key][1], step)
                done.add(key)
            # 4. barrier: report who is waiting for whom
            if len(done) == len(moves):
                break
            for key in done - reported_waiting:
                late = sorted(set(moves) - done)
                self.get_logger().info(
                    f"  {key} reached {moves[key][1]}; waiting for {', '.join(late)} "
                    f"before step {step + 1}"
                )
                reported_waiting.add(key)
                self.waits_for_others += 1
            if now > deadline:
                raise RuntimeError(f"Timed out in step {step}; stopping")
        self.handles.clear()

    def check_arrival(self, key, cell, step):
        positions = self.positions()
        if positions is None:
            raise RuntimeError("Lost fresh map TF while checking arrival")
        error = math.dist(positions[key], self.grid.cell_to_map(cell))
        if error > ARRIVAL_TOLERANCE_M:
            raise RuntimeError(
                f"{key} reported success at step {step} but is {error:.2f} m from {cell}"
            )

    def run(self):
        self.preflight()  # lifecycle nodes, actions, TF, odometry, start poses
        for key, points in self.paths.items():  # shown as "reference path" in RViz
            self.path_publishers[key].publish(self.path(points))
        start = self.sim_now()
        for step in range(1, self.horizon):
            self.execute_step(step)
        self.check_endpoints("goal", ARRIVAL_TOLERANCE_M)
        self.get_logger().info(
            "PASS: both robots reached their scheduled goals | "
            f"time {self.sim_now() - start:.1f} s (sim) | "
            f"min separation {self.min_separation:.3f} m "
            f"(required {2 * self.radius:.3f} m) | "
            f"barrier waits {self.waits_for_others}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--schedule", default=str(LAB / "results/schedule.json"))
    parser.add_argument(
        "--delay", type=parse_delay, action="append", default=[],
        help="ROBOT:STEP:SECONDS, e.g. B:4:10 (repeatable)",
    )
    args = parser.parse_args()
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = ScheduleExecutor(args.schedule, dict(args.delay))
    try:
        node.run()
    except (RuntimeError, ValueError, KeyboardInterrupt) as error:
        node.get_logger().error(f"STOP: {error}")
        return 1
    finally:
        node.cancel_goals()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
