"""make decode: the robot camera to /<robot>/camera/video_raw, plus the course ArUco reader.

decoder:=tolerant (default) runs scripts/camera_decoder.py: it keeps decoding after a lost
H.264 packet instead of going blank until the next keyframe (which on Wi-Fi hid signs the
robot turned past), keeps FASTRTPS_DEFAULT_PROFILES_FILE so it reaches the robot where DDS
multicast is blocked, republishes the packets on camera/video_relayed for RViz, and logs
packet loss every 10 s. decoder:=course runs the course decoder (packages/camera_decoder)
as before; it drops the profile, so with USE_SIM_TIME=false and a profile set
scripts/camera_relay.py republishes the robot's packets on camera/video_relayed for it.

With USE_SIM_TIME=false it also publishes the camera's static TF from
config/camera_mount_real.yaml: the robots' description has no camera frame, and without it
the blind search cannot place a sign on the map.
"""

import math
import os
from pathlib import Path

import yaml

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, Shutdown)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

LAB = Path(__file__).resolve().parents[1]


def _camera_tf(robot):
    """Static base_link -> camera_link -> camera_optical_frame from config/camera_mount_real.yaml."""
    mount = yaml.safe_load((LAB / "config/camera_mount_real.yaml").read_text())
    x, y, z = (float(v) for v in mount["xyz_m"])
    roll, pitch, yaw = (math.radians(float(v)) for v in mount["rpy_deg"])
    print(f"[decode.launch] camera TF: {robot}/base_link -> camera_link at ({x}, {y}, {z}) m, "
          f"rpy {mount['rpy_deg']} deg", flush=True)

    def static(name, parent, child, xyz, rpy):
        args = []
        for key, value in zip(("--x", "--y", "--z", "--roll", "--pitch", "--yaw"), (*xyz, *rpy)):
            args += [key, repr(value)]
        return Node(package="tf2_ros", executable="static_transform_publisher", name=name,
                    arguments=[*args, "--frame-id", f"{robot}/{parent}", "--child-frame-id", f"{robot}/{child}"],
                    output="log")

    # optical frame: z forward, x right, y down (REP 103), as in SIM (scripts/sim_assets.py)
    return [static("camera_mount_tf", "base_link", "camera_link", (x, y, z), (roll, pitch, yaw)),
            static("camera_optical_tf", "camera_link", "camera_optical_frame", (0.0, 0.0, 0.0),
                   (-math.pi / 2, 0.0, -math.pi / 2))]


def _stop_session(event, context):
    """As the course launch: a camera process that ends ends make decode."""
    if context.is_shutdown:
        return []
    if event.returncode:
        raise RuntimeError(f"{event.process_name} exited with status {event.returncode}")
    return [Shutdown(reason=f"{event.process_name} closed")]


def _actions(context):
    robot = LaunchConfiguration("robot_name").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    decoder = LaunchConfiguration("decoder").perform(context)
    actions = []
    camera_tf = LaunchConfiguration("camera_tf").perform(context)
    if camera_tf == "true" or (camera_tf == "auto" and use_sim_time == "false"):
        actions.extend(_camera_tf(robot))

    if decoder == "tolerant":
        print("[decode.launch] decoder: tolerant (scripts/camera_decoder.py)", flush=True)
        task_config = "config/static/sim_task.yaml" if use_sim_time == "true" else "config/real_mission.yaml"
        return actions + [
            ExecuteProcess(
                cmd=["python3", str(LAB / "scripts/camera_decoder.py"), "--robot-name", robot],
                name="camera_decoder", output="screen", on_exit=_stop_session),
            ExecuteProcess(
                cmd=["bash", str(LAB / "scripts/python.sh"), str(LAB / "scripts/aruco.py"),
                     "--robot-name", robot, "--use-sim-time", use_sim_time,
                     "--task-config", str(LAB / task_config)],
                name="aruco", output="screen", on_exit=_stop_session),
        ]

    choice = LaunchConfiguration("camera_relay").perform(context)
    profile = os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE", "").strip()
    relay = choice == "true" or (choice == "auto" and use_sim_time == "false" and bool(profile))
    print(f"[decode.launch] decoder: course; camera relay: {'on' if relay else 'off'}"
          f"{f' (profile {profile})' if relay and profile else ''}", flush=True)
    decoder_args = {"robot_name": robot, "use_sim_time": use_sim_time}
    if relay:
        decoder_args["input_topic"] = f"/{robot}/camera/video_relayed"
        actions.append(ExecuteProcess(
            cmd=["python3", str(LAB / "scripts/camera_relay.py"), "--robot-name", robot],
            name="camera_relay", output="screen",
            on_exit=[Shutdown(reason="camera_relay closed")]))
    actions.append(IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(LAB / "packages/camera_decoder/decode_camera.launch.py")),
        launch_arguments=decoder_args.items()))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_name", description="Full robot name, e.g. tb_ada"),
        DeclareLaunchArgument("use_sim_time", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument(
            "decoder", default_value="tolerant", choices=["tolerant", "course"],
            description="tolerant: scripts/camera_decoder.py; course: packages/camera_decoder"),
        DeclareLaunchArgument(
            "camera_relay", default_value="auto", choices=["auto", "true", "false"],
            description="decoder:=course only. auto: relay when USE_SIM_TIME=false and FASTRTPS_DEFAULT_PROFILES_FILE is set"),
        DeclareLaunchArgument(
            "camera_tf", default_value="auto", choices=["auto", "true", "false"],
            description="auto: publish the camera TF (config/camera_mount_real.yaml) when USE_SIM_TIME=false"),
        OpaqueFunction(function=_actions),
    ])
