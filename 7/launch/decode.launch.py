"""make decode: the course camera decoder, behind a relay when the robot is reached by unicast.

The decoder (packages/camera_decoder) drops FASTRTPS_DEFAULT_PROFILES_FILE, so on a network
that blocks DDS multicast it cannot see the robot. With USE_SIM_TIME=false and a profile set
in .env, scripts/camera_relay.py (which keeps the profile) republishes the robot's packets on
/<robot>/camera/video_relayed and the decoder reads those instead. Otherwise (SIM, or a
network where multicast works) this is the decoder launch unchanged.
"""

import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction, Shutdown)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

LAB = Path(__file__).resolve().parents[1]


def _actions(context):
    robot = LaunchConfiguration("robot_name").perform(context)
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context)
    choice = LaunchConfiguration("camera_relay").perform(context)
    profile = os.environ.get("FASTRTPS_DEFAULT_PROFILES_FILE", "").strip()
    relay = choice == "true" or (choice == "auto" and use_sim_time == "false" and bool(profile))
    print(f"[decode.launch] camera relay: {'on' if relay else 'off'}"
          f"{f' (profile {profile})' if relay and profile else ''}", flush=True)

    decoder_args = {"robot_name": robot, "use_sim_time": use_sim_time}
    actions = []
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
            "camera_relay", default_value="auto", choices=["auto", "true", "false"],
            description="auto: relay when USE_SIM_TIME=false and FASTRTPS_DEFAULT_PROFILES_FILE is set"),
        OpaqueFunction(function=_actions),
    ])
