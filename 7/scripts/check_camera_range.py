#!/usr/bin/env python3
"""Check the decoder's sign distances against a tape measure; suggest camera.hfov_deg.

The real robot publishes no camera_info, so camera_decoder.py solves PnP with an ideal
pinhole from camera.hfov_deg. If that angle is wrong every distance is off by the same
factor, signs land in front of or behind their walls, and the entrance poses built from
them are wrong. Put a sign straight in front of the camera, facing it, measure the
distance from the lens to the sign, and run (with make decode running):

    source .env && python3 scripts/check_camera_range.py --distance 1.00

It prints the decoder's median distance per sign and the hfov_deg that makes it match.
Repeat at two distances (e.g. 0.6 and 1.2 m); the suggestions should agree. If they do
not, the sign size (markers.black_square_m) is wrong rather than the angle.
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
import yaml
from aruco_opencv_msgs.msg import ArucoDetection

LAB = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distance", type=float, required=True, help="measured lens-to-sign distance, metres")
    parser.add_argument("--robot-name", default=os.environ.get("ROBOT_NAME", ""))
    parser.add_argument("--config", default=str(LAB / "blind/config_real.yaml"))
    parser.add_argument("--seconds", type=float, default=4.0)
    args = parser.parse_args()
    if not args.robot_name:
        sys.exit("--robot-name or ROBOT_NAME is needed")
    hfov = math.radians(float(yaml.safe_load(Path(args.config).read_text())["camera"]["hfov_deg"]))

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

    print(f"{frames[0]} frames on {topic} in {args.seconds:.0f} s; decoder assumes hfov_deg {math.degrees(hfov):.1f}")
    if not frames[0]:
        sys.exit("no frames: is make decode running (and .env sourced)?")
    if not ranges:
        sys.exit("no sign in view")
    for mid, zs in sorted(ranges.items()):
        z = statistics.median(zs)
        # PnP distance scales with the focal length: z_true / z_est = f_true / f_assumed
        suggested = math.degrees(2 * math.atan(math.tan(hfov / 2) * z / args.distance))
        print(f"  id {mid}: {len(zs)} frames, decoder distance {z:.3f} m vs measured {args.distance:.3f} m "
              f"({100 * (z / args.distance - 1):+.0f}%) -> hfov_deg {suggested:.1f}")


if __name__ == "__main__":
    main()
