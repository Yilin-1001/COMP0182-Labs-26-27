"""Localise one TurtleBot on the shared arena map."""

import math
import re
from pathlib import Path
from runpy import run_path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def localise_robot(context):
    name = LaunchConfiguration("robot_name").perform(context)
    if not re.fullmatch(r"tb_[A-Za-z0-9_]+", name):
        raise ValueError("Use a robot name such as tb_ada")
    manual = LaunchConfiguration("manual_localisation").perform(context) == "true"
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context) == "true"
    if not use_sim_time and not manual:
        raise ValueError("Hardware localisation requires manual initialisation")
    initial = {"set_initial_pose": False, "always_reset_initial_pose": True}
    if not manual:
        x, y, yaw = (float(LaunchConfiguration(key).perform(context)) for key in ("x", "y", "yaw"))
        if not all(math.isfinite(value) for value in (x, y, yaw)):
            raise ValueError("Give finite map coordinates for x, y and yaw")
        initial = {"set_initial_pose": True, "initial_pose.x": x, "initial_pose.y": y, "initial_pose.yaw": yaw}

    config = Path(__file__).resolve().parents[1] / "config"
    helpers = run_path(str(Path(__file__).with_name("amcl.launch.py")))
    tuning = helpers["_tuning_parameters"](config / "amcl_tuning.yaml")
    # optional Nav2 AMCL parameters applied after the tuning (Challenge 2: ARENA=real). Read
    # into a dict: entries under the node's own name outrank a file's "/**" entries.
    extra = LaunchConfiguration("amcl_params_file").perform(context).strip()
    overrides = []
    if extra:
        document = yaml.safe_load(Path(extra).read_text())
        try:
            overrides = [dict(document["/**"]["ros__parameters"])]
        except (KeyError, TypeError):
            raise ValueError(f"{extra}: expected /**: ros__parameters: {{...}}") from None
    return [
        Node(
            package="nav2_amcl",
            executable="amcl",
            name="amcl",
            namespace=name,
            parameters=[
                str(config / "static/amcl.yaml"),
                tuning,
                {
                    "use_sim_time": use_sim_time,
                    "base_frame_id": f"{name}/base_footprint",
                    "odom_frame_id": f"{name}/odom",
                    "scan_topic": "scan",
                    "map_topic": "/map",
                },
                # Preserve automatic YAML overrides. Manual mode must always wait for RViz.
                *([*overrides, initial] if manual else [initial, *overrides]),
            ],
            output="screen",
            on_exit=helpers["_stop_session"],
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_localisation",
            namespace=name,
            parameters=[{
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": ["amcl"],
                "bond_timeout": 0.0,
                "attempt_respawn_reconnection": False,
            }],
            output="screen",
            on_exit=helpers["_stop_session"],
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_name", description="Robot namespace, e.g. tb_ada"),
        DeclareLaunchArgument("use_sim_time", default_value="true", choices=["true", "false"]),
        DeclareLaunchArgument("manual_localisation", default_value="false", choices=["true", "false"]),
        DeclareLaunchArgument("x", default_value="", description="Initial map x in metres"),
        DeclareLaunchArgument("y", default_value="", description="Initial map y in metres"),
        DeclareLaunchArgument("yaw", default_value="", description="Initial map heading in radians"),
        DeclareLaunchArgument("amcl_params_file", default_value="",
                              description="Nav2 AMCL parameters applied after amcl_tuning.yaml"),
        OpaqueFunction(function=localise_robot),
    ])
