"""Wait until <robot>/odom -> <robot>/base_footprint is in TF, before Nav2 starts.

Nav2's local costmap blocks its activation until this transform exists. If it
arrives late (slow Wi-Fi, bringup still starting), the lifecycle manager's
service call times out and Nav2 aborts its bringup for good: every server stays
inactive and nothing reports it except the Nav2 log. Waiting here first avoids
that, and says what is missing.
"""

import argparse
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("robot_name")
    parser.add_argument("--timeout", type=float, default=180.0, help="seconds (0: wait forever)")
    args = parser.parse_args()
    odom, base = f"{args.robot_name}/odom", f"{args.robot_name}/base_footprint"

    rclpy.init()
    node = Node("wait_for_odom_tf")
    buffer = Buffer()
    TransformListener(buffer, node)
    start = last_note = time.monotonic()
    status = 1
    try:
        while args.timeout <= 0 or time.monotonic() - start < args.timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            if buffer.can_transform(odom, base, Time()):
                print(f"[nav] TF {odom} -> {base} is live after {time.monotonic() - start:.0f} s: starting Nav2",
                      flush=True)
                status = 0
                break
            if time.monotonic() - last_note >= 5.0:
                last_note = time.monotonic()
                print(f"[nav] waiting for TF {odom} -> {base} ({last_note - start:.0f} s): "
                      "is the robot bringup (or make sim) running and the network up?", flush=True)
        else:
            print(f"[nav] no TF {odom} -> {base} after {args.timeout:.0f} s: Nav2 not started", file=sys.stderr)
    except KeyboardInterrupt:
        status = 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return status


if __name__ == "__main__":
    sys.exit(main())
