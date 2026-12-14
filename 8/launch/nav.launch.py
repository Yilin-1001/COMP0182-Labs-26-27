"""Nav2 controller and a single bridge to the Python A*."""

import json
import math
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


def _nodes(context, *, hardware_dqn=False):
    name = LaunchConfiguration("robot_name").perform(context)
    if not re.fullmatch(r"tb_[A-Za-z0-9_]+", name):
        raise ValueError("robot_name must be tb_<NAME> (e.g. tb_ada)")

    config = Path(__file__).resolve().parents[1] / "config"
    # empty: config/nav_tuning.yaml; ARENA=real passes Lab 7's nav_tuning_real.yaml
    override = context.launch_configurations.get("tuning_file", "").strip()
    tuning_file = Path(override).expanduser().resolve() if override else config / "nav_tuning.yaml"
    tuning = yaml.safe_load(tuning_file.read_text())
    # optional switch: the controller's own costmap collision check (Nav2 default on)
    collision_check = tuning.pop("controller_collision_check", True) if isinstance(tuning, dict) else True
    if type(collision_check) is not bool:
        raise ValueError(f"{tuning_file.name}: controller_collision_check must be true or false")
    if not isinstance(tuning, dict) or any(
        type(value) not in (int, float) or not math.isfinite(value) or value <= 0
        for value in tuning.values()
    ):
        raise ValueError(f"{tuning_file.name} must contain positive finite numbers")
    print(f"[nav.launch] {name}: Nav2 tuning {tuning_file}", flush=True)

    if hardware_dqn:
        collision_check = True
        tuning.update(max_speed_mps=0.06, max_turn_rate_radps=0.3)
    radius = tuning["body_radius_m"] + tuning["body_clearance_m"]
    square = json.dumps(
        [[radius, radius], [radius, -radius], [-radius, -radius], [-radius, radius]]
    )
    # optional: the robot's outline for the controller and collision monitor; the global
    # costmap keeps the square, so the planner still keeps its centre `radius` from walls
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
        SetLaunchConfiguration("controller_collision_check", str(collision_check).lower()),
    ]
    # optional: where RegulatedPurePursuit starts slowing for the end of the path; on
    # 15 cm grid edges Humble's 0.6 m default keeps the robot at its minimum approach speed
    tuning.setdefault("approach_slowdown_m", 0.6)
    # optional: the controller's collision check rasterises the outline on this grid
    tuning.setdefault("local_costmap_resolution_m", 0.025)
    tuning.setdefault("local_costmap_size_m", 3)
    if type(tuning["local_costmap_size_m"]) is not int:
        raise ValueError(f"{tuning_file.name}: local_costmap_size_m must be a whole number of metres")
    # optional: heading error above which the controller turns in place before driving
    tuning.setdefault("rotate_min_angle_rad", 0.785)
    # optional: how long the controller may stay within 5 cm of one spot before it aborts
    tuning.setdefault("progress_timeout_s", 10.0)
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
    if hardware_dqn:
        actions.pop()  # FollowPath needs no student planner
        servers = [s for s in servers if s[1] in ("controller_server", "velocity_smoother", "collision_monitor")]
        params = params[1:]  # use only the scoped YAML with the isolated velocity output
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
                "tuning_file", default_value="", description="Nav2 tuning YAML (empty: config/nav_tuning.yaml)"
            ),
            OpaqueFunction(function=_nodes),
        ]
    )
