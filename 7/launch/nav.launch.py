"""Nav2 controller and a single bridge to the Python A*."""

import json
import math
import os
import re
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    SetLaunchConfiguration,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue


def _nodes(context):
    name = LaunchConfiguration("robot_name").perform(context)
    if not re.fullmatch(r"tb_[A-Za-z0-9_]+", name):
        raise ValueError("robot_name must be tb_<NAME> (e.g. tb_ada)")

    config = Path(__file__).resolve().parents[1] / "config"
    # ARENA=real: the real-size arena's tuning (also for the real robot in that arena)
    arena = LaunchConfiguration("arena").perform(context).strip().lower() or "practice"
    if arena not in ("practice", "real"):
        raise ValueError("arena must be practice or real")
    tuning_file = config / ("nav_tuning_real.yaml" if arena == "real" else "nav_tuning.yaml")
    override = LaunchConfiguration("tuning_file").perform(context).strip()
    if override:
        tuning_file = Path(override).expanduser().resolve()
    tuning = yaml.safe_load(tuning_file.read_text())
    if not isinstance(tuning, dict) or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in tuning.values()
    ):
        raise ValueError(f"{tuning_file.name} must contain positive finite numbers")
    print(f"[nav.launch] Nav2 tuning: {tuning_file}", flush=True)

    radius = tuning["body_radius_m"] + tuning["body_clearance_m"]
    square = json.dumps(
        [[radius, radius], [radius, -radius], [-radius, -radius], [-radius, radius]]
    )
    # optional: the robot's true outline for the controller and collision monitor; the
    # global costmap keeps the square, so the planner still keeps its centre `radius` from walls
    outline = ("footprint_front_m", "footprint_rear_m", "footprint_half_width_m")
    if any(key in tuning for key in outline):
        if not all(key in tuning for key in outline):
            raise ValueError(f"{tuning_file.name}: give all of {', '.join(outline)} or none")
        front, rear, half = (tuning[key] for key in outline)
        footprint = json.dumps([[front, half], [front, -half], [-rear, -half], [-rear, half]])
    else:
        footprint = square
    use_sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    params = [
        ParameterFile(str(config / "static/nav2.yaml"), allow_substs=True),
        {"use_sim_time": use_sim_time},
    ]
    servers = [
        ("nav2_controller", "controller_server"),
        ("nav2_planner", "planner_server"),
        ("nav2_behaviors", "behavior_server"),
        ("nav2_velocity_smoother", "velocity_smoother"),
        ("nav2_collision_monitor", "collision_monitor"),
        ("nav2_bt_navigator", "bt_navigator"),
        ("nav2_waypoint_follower", "waypoint_follower"),
    ]
    actions = [
        SetLaunchConfiguration("agent_name", name),
        SetLaunchConfiguration("lab_config_dir", str(config / "static")),
        SetLaunchConfiguration("collision_footprint", footprint),
        SetLaunchConfiguration("planner_footprint", square),
    ]
    # costmap obstacle layer ranges, progress time and turn acceleration, unless the tuning file sets them
    actions.extend(SetLaunchConfiguration(key, value) for key, value in (
        ("obstacle_mark_range_m", "3.4"), ("obstacle_clear_range_m", "3.5"),
        ("progress_time_allowance_s", "10.0"), ("max_turn_accel_radps2", "0.5")))
    actions.extend(SetLaunchConfiguration(key, str(value)) for key, value in tuning.items())
    actions.append(
        Node(
            package="planner",
            executable="planner_service.py",
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "exercise_file": ParameterValue(str(config.parent / "exercises/planner.py"), value_type=str),
            }],
        )
    )
    for package, executable in servers:
        actions.append(
            Node(
                package=package,
                executable=executable,
                name=executable,
                output="screen",
                parameters=params,
                remappings=(
                    [("cmd_vel", "cmd_vel_nav")]
                    if executable in ("controller_server", "behavior_server", "velocity_smoother")
                    else []
                ),
            )
        )

    actions.append(
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
            parameters=[
                {
                    "use_sim_time": ParameterValue(
                        LaunchConfiguration("use_sim_time"), value_type=bool
                    ),
                    "autostart": True,
                    "node_names": [executable for _, executable in servers],
                }
            ],
        )
    )

    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "robot_name", description="Full namespace tb_<NAME> (e.g. tb_ada)"
            ),
            DeclareLaunchArgument(
                "use_sim_time", default_value="true", choices=["true", "false"]
            ),
            DeclareLaunchArgument(
                "arena", default_value=os.environ.get("ARENA", "") or "practice",
                description="practice uses config/nav_tuning.yaml, real config/nav_tuning_real.yaml",
            ),
            DeclareLaunchArgument(
                "tuning_file", default_value=os.environ.get("NAV_TUNING", ""),
                description="another Nav2 tuning file (empty: the arena's)",
            ),
            OpaqueFunction(function=_nodes),
        ]
    )
