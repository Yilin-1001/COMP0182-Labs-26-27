#!/usr/bin/env python3
"""Compare median sign depth with the measured lens-to-sign distance.

Face a sign directly towards the camera and run this in the same REAL environment
as make decode. Only cameras using the HFOV fallback get a tuning suggestion.

    python3 scripts/check_camera_range.py --distance 1.00
"""

import argparse
import math
import os
from pathlib import Path
import statistics
import sys
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile
from aruco_opencv_msgs.msg import ArucoDetection

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / "blind"))
import settings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=float, required=True, help="measured lens-to-sign distance, metres")
    parser.add_argument("--robot-name", default=os.environ.get("ROBOT_NAME", ""))
    parser.add_argument("--config", default=str(LAB / "blind/config_real.yaml"))
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args()
    if not args.robot_name:
        sys.exit("--robot-name or ROBOT_NAME is needed")
    camera = settings.for_robot(settings.load(args.config), args.robot_name, sim=False)["camera"]
    hfov = math.radians(camera["hfov_deg"])

    rclpy.init()
    node = Node("check_camera_range")
    ranges: dict[int, list[float]] = {}
    frames = [0]

    def on_detections(msg):
        frames[0] += 1
        for m in msg.markers:
            ranges.setdefault(int(m.marker_id), []).append(float(m.pose.position.z))

    topic = f"/{args.robot_name}/camera/aruco_detections"
    node.create_subscription(ArucoDetection, topic, on_detections, QoSProfile(depth=10))
    end = time.monotonic() + args.seconds
    while time.monotonic() < end:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()

    print(f"{frames[0]} frames on {topic} in {args.seconds:.0f} s; configured HFOV {math.degrees(hfov):.2f} deg")
    if not frames[0]:
        sys.exit("no frames: is make decode running (and .env sourced)?")
    if not ranges:
        sys.exit("no sign in view")
    for mid, zs in sorted(ranges.items()):
        z = statistics.median(zs)
        print(f"  id {mid}: {len(zs)} frames, decoder distance {z:.3f} m vs measured {args.distance:.3f} m "
              f"({100 * (z / args.distance - 1):+.0f}%)")
        if "calibration" not in camera:
            suggested = math.degrees(2 * math.atan(math.tan(hfov / 2) * z / args.distance))
            print(f"    suggested fallback hfov_deg {suggested:.1f}")


if __name__ == "__main__":
    main()
