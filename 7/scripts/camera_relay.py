#!/usr/bin/env python3
"""Relay a robot's H.264 camera packets to a topic the camera decoder can reach.

On a network that blocks DDS multicast (the lab Wi-Fi), the robot is found only through
the unicast profile in FASTRTPS_DEFAULT_PROFILES_FILE (.env). The camera decoder drops
that profile on purpose, so it never sees the robot. This process keeps the profile,
subscribes to the robot's packets and republishes them unchanged on this computer, where
the decoder finds them. Publishes no motion.
"""

import argparse
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-name", required=True)
    parser.add_argument("--input-topic", default="camera/video_encoded")
    parser.add_argument("--output-topic", default="camera/video_relayed")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", args.robot_name):
        parser.error("robot-name must be the robot name without a leading slash")

    import rclpy
    from rclpy.executors import ExternalShutdownException
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from ffmpeg_image_transport_msgs.msg import FFMPEGPacket

    rclpy.init()
    node = rclpy.create_node("camera_relay", namespace=f"/{args.robot_name}")
    # the decoder subscribes best effort; a reliable relay would only add latency on Wi-Fi
    qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
    publisher = node.create_publisher(FFMPEGPacket, args.output_topic, qos)
    relayed = 0

    def forward(message):
        nonlocal relayed
        publisher.publish(message)
        relayed += 1
        if relayed == 1:
            node.get_logger().info(f"Camera packets arriving; relaying to {publisher.topic_name}")

    subscription = node.create_subscription(FFMPEGPacket, args.input_topic, forward, qos)
    node.get_logger().info(f"Waiting for {subscription.topic_name}")
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
