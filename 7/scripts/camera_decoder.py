#!/usr/bin/env python3
"""Decode the robot's H.264 camera and publish the ArUco markers in it, not the image.

make blind needs no pixels: per frame it needs the frame's stamp and camera frame
(for TF), which signs are in it, and each sign's pose relative to the camera. This
node decodes the stream with the course decoder (packages/camera_decoder,
decode_camera_h264.Decoder, unchanged), detects the markers and solves each one's
pose (solvePnP IPPE_SQUARE, blind/vision.py), and publishes one
aruco_opencv_msgs/ArucoDetection per decoded frame on /<robot>/camera/aruco_detections:

  header       the frame's stamp and camera optical frame (as the image had)
  markers[]    marker_id and its pose in that frame (marker +z out of its face)

A frame without a marker is published too, with no markers: make blind counts
consecutive frames to confirm an entrance. Compared with camera/video_raw (720 x 480
BGR, about 16 MB/s at 15 fps) this is some hundred bytes a frame.

Unlike the course decoder it keeps FASTRTPS_DEFAULT_PROFILES_FILE, so on a network
that blocks multicast it reaches the robot through the unicast profile directly.
Marker side and dictionary come from blind/settings.marker_task, as make blind reads
them. Calibrated robots use their own K and D. Other cameras use camera_info
or fall back to the configured HFOV. Every 10 s it logs packets, frames and detections.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / "blind"), str(LAB / "scripts"), str(LAB / "packages/camera_decoder")]

from decode_camera_h264 import Decoder  # noqa: E402  (the course decoder, unchanged)
import settings  # noqa: E402
from vision import default_intrinsics, detect_markers, make_detector, matrix_quaternion  # noqa: E402


class FeatureExtractor:
    """Decoded frame -> [(marker id, R_cam_marker, t_cam_marker)]: no ROS, for tests too."""

    def __init__(self, side_m: float, dictionary: str, hfov_rad: float, ids=None, calibration=None):
        self.side_m = side_m
        self.hfov_rad = hfov_rad
        self.ids = None if ids is None else set(ids)
        self.detect = make_detector(dictionary)
        self.camera_matrix = None
        self.dist_coeffs = None
        self.intrinsics = "none"
        self.expected_size = None
        if calibration is not None:
            import numpy as np
            self.expected_size = (calibration["width"], calibration["height"])
            self.camera_matrix = np.asarray(calibration["K"], dtype=float)
            self.dist_coeffs = np.asarray(calibration["D"], dtype=float)
            self.intrinsics = "calibration"

    def set_camera_info(self, k, d):
        if self.intrinsics in ("none", "hfov") and k[0] > 0:
            import numpy as np
            self.camera_matrix = np.array(k, dtype=float).reshape(3, 3)
            self.dist_coeffs = np.array(d, dtype=float) if len(d) else np.zeros(5)
            self.intrinsics = "camera_info"

    def markers(self, gray):
        h, w = gray.shape[:2]
        if self.expected_size and (w, h) != self.expected_size:
            raise ValueError(f"Camera frame {w}x{h} does not match calibration {self.expected_size}")
        if self.camera_matrix is None:
            self.camera_matrix, self.dist_coeffs = default_intrinsics(w, h, self.hfov_rad)
            self.intrinsics = "hfov"
        return detect_markers(gray, self.detect, self.side_m, self.camera_matrix, self.dist_coeffs, self.ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot-name", required=True)
    parser.add_argument("--input-topic", default="camera/video_encoded")
    parser.add_argument("--output-topic", default="camera/aruco_detections")
    parser.add_argument("--arena", default="", help="practice or real (default: $ARENA)")
    parser.add_argument("--config", default="", help="blind settings file (default: the arena's)")
    parser.add_argument("--use-sim-time", default="true", choices=["true", "false"])
    args, _ = parser.parse_known_args()

    from aruco_opencv_msgs.msg import ArucoDetection, MarkerPose
    from ffmpeg_image_transport_msgs.msg import FFMPEGPacket
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo

    from arenas import arena_name

    sim = args.use_sim_time == "true"
    arena = arena_name(args.arena)
    cfg = settings.load(settings.config_path(arena, args.config))
    key, side, dictionary = settings.marker_task(cfg, arena, sim)
    camera = settings.for_robot(cfg, args.robot_name, sim)["camera"]
    extractor = FeatureExtractor(side, dictionary, math.radians(camera["hfov_deg"]), ids=key,
                                 calibration=camera.get("calibration"))

    rclpy.init()
    node = rclpy.create_node("camera_decoder", namespace=f"/{args.robot_name}")
    log = node.get_logger()
    publisher = node.create_publisher(ArucoDetection, args.output_topic, QoSProfile(depth=10))
    decoder = Decoder()
    stats = {"packets": 0, "frames": 0, "with_markers": 0, "seen": set()}
    started = time.monotonic()
    last_report = [started]

    def on_info(msg):
        had = extractor.intrinsics
        extractor.set_camera_info(msg.k, msg.d)
        if extractor.intrinsics != had:
            log.info(f"Intrinsics from {msg.width}x{msg.height} camera_info")

    def on_packet(message):
        stats["packets"] += 1
        for frame, header in decoder.decode(message):
            if extractor.camera_matrix is None and time.monotonic() - started < 3.0:
                continue  # give camera_info a moment before falling back to the ideal pinhole
            gray = frame.to_ndarray(format="gray")
            had = extractor.intrinsics
            found = extractor.markers(gray)
            if had == "none" and extractor.intrinsics == "hfov":
                log.warning("No camera_info: solvePnP uses the ideal pinhole from hfov_deg")
            out = ArucoDetection()
            out.header = header
            for marker_id, R, t in found:
                m = MarkerPose()
                m.marker_id = marker_id
                m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in t)
                q = m.pose.orientation
                q.x, q.y, q.z, q.w = matrix_quaternion(R)
                out.markers.append(m)
            publisher.publish(out)
            stats["frames"] += 1
            stats["with_markers"] += bool(found)
            stats["seen"].update(i for i, _, _ in found)
        now = time.monotonic()
        if now - last_report[0] >= 10.0:
            span = now - last_report[0]
            log.info(f"{stats['packets'] / span:.1f} packets/s, {stats['frames'] / span:.1f} frames/s, "
                     f"{stats['with_markers']} frames with markers {sorted(stats['seen']) or ''}")
            stats.update(packets=0, frames=0, with_markers=0, seen=set())
            last_report[0] = now

    best_effort = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    if extractor.intrinsics == "calibration":
        log.info(f"Using {args.robot_name} calibrated K and D for {extractor.expected_size}, "
                 f"HFOV {camera['hfov_deg']:.2f} deg")
    else:
        node.create_subscription(CameraInfo, "camera/camera_info", on_info, best_effort)
    sub = node.create_subscription(FFMPEGPacket, args.input_topic, on_packet, best_effort)
    log.info(f"Decoding {sub.topic_name}; ArUco poses ({dictionary}, {side * 1000:.0f} mm, ids {sorted(key)}) "
             f"on {publisher.topic_name}; no images are published")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    try:
        main()
    except ImportError as error:
        sys.exit(f"FAIL: camera decoder dependency unavailable ({error}). Check ROS Humble, python3-av, "
                 "ros-humble-aruco-opencv-msgs and ros-humble-ffmpeg-image-transport-msgs.")
