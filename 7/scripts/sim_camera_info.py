"""Publish Gazebo sensor timestamps with the same full calibration used for rendering.

Gazebo Classic's ROS camera plugin writes fx into both focal entries of K and P.
"""
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo
import yaml

from sim_assets import CAMERA_PROFILES


def main():
    profile = yaml.safe_load(CAMERA_PROFILES.read_text())["sim"]
    k = [v for row in profile["K"] for v in row]
    projection = [v for row in profile["K"] for v in (*row, 0.0)]
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("sim_camera_info", namespace=f"/{sys.argv[1]}")
    publisher = node.create_publisher(CameraInfo, "camera/camera_info", 5)

    def forward(msg):
        msg.k = k
        msg.p = projection
        msg.distortion_model = "plumb_bob"
        msg.d = profile["D"]
        publisher.publish(msg)

    node.create_subscription(CameraInfo, "camera/gazebo_info", forward, qos_profile_sensor_data)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
