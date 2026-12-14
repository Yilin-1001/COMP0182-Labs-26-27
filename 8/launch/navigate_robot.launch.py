"""Start navigation for one robot."""

from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    OpaqueFunction,
    RegisterEventHandler,
)
from launch.event_handlers import OnShutdown
from launch.frontend.parse_substitution import parse_substitution
from launch.substitutions import LaunchConfiguration
from launch.utilities import perform_substitutions
from launch_ros.actions import (
    Node,
    PushRosNamespace,
    SetParameter,
    SetParametersFromFile,
    SetRemap,
)


def scope_parameters(context, name, hardware=False):
    """Put the Nav2 parameters under the names of this robot's nodes."""
    template = (Path(__file__).resolve().parents[1] / "config/static/nav2.yaml").read_text(encoding="utf-8")
    parameters = yaml.safe_load(perform_substitutions(context, parse_substitution(template)))
    if hardware:
        parameters["collision_monitor"]["ros__parameters"]["cmd_vel_out_topic"] = f"/{name}/dqn_checked_vel"
    # Challenge 2 only. Preserve the regular checker outside the narrow F1 row.
    if "f1_goal_tolerance_m" in context.launch_configurations:
        controller = parameters["controller_server"]["ros__parameters"]
        controller["goal_checker_plugins"].append("f1_goal_checker")
        controller["f1_goal_checker"] = dict(controller["goal_checker"],
            xy_goal_tolerance=float(context.launch_configurations["f1_goal_tolerance_m"]))
    directory = TemporaryDirectory(prefix=f"{name}_nav_")
    path = Path(directory.name) / "nav2.yaml"
    path.write_text(yaml.safe_dump({name: parameters}), encoding="utf-8")
    return [
        RegisterEventHandler(OnShutdown(on_shutdown=lambda *_: directory.cleanup())),
        SetParametersFromFile(str(path)),
    ]


def navigate_robot(context):
    name = LaunchConfiguration("robot_name").perform(context)
    hardware = LaunchConfiguration("hardware_dqn").perform(context) == "true"
    context.launch_configurations["use_sim_time"] = "false" if hardware else "true"
    actions = run_path(str(Path(__file__).with_name("nav.launch.py")))["_nodes"](context, hardware_dqn=hardware)
    # scope the tuning variables before starting the servers and costmaps
    first_node = next(i for i, action in enumerate(actions) if isinstance(action, Node))
    actions.insert(first_node, OpaqueFunction(function=scope_parameters, args=[name, hardware]))
    return [
        PushRosNamespace(name),
        SetParameter(name="use_sim_time", value=not hardware),
        # the planner and its client both use this absolute service name
        SetRemap(src="/student_plan", dst=f"/{name}/student_plan"),
        *actions,
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("robot_name", description="Robot namespace, e.g. tb_ada"),
        DeclareLaunchArgument("tuning_file", default_value="", description="Nav2 tuning YAML"),
        DeclareLaunchArgument("hardware_dqn", default_value="false", choices=["true", "false"]),
        OpaqueFunction(function=navigate_robot),
    ])
