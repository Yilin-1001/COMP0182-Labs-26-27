"""Start a simulation, localisation, navigation or RViz session for Lab 8."""

import math
import os
import re
import sys
import tempfile
from pathlib import Path
from runpy import run_path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    TimerAction,
)
from launch.event_handlers import OnShutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def robot_poses(filename):
    """Read robot namespaces and world poses from a YAML list."""
    entries = yaml.safe_load(Path(filename).read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("List at least one robot in the robots file")

    robots = {}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"robot_name", "x", "y", "yaw"}:
            raise ValueError("Each robot needs robot_name, x, y and yaw")
        name = entry["robot_name"]
        if not isinstance(name, str) or not re.fullmatch(r"tb_[A-Za-z0-9_]+", name):
            raise ValueError("Use a robot name such as tb_ada")
        if name in robots:
            raise ValueError(f"Robot names must be unique: {name}")
        pose = [entry["x"], entry["y"], entry["yaw"]]
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in pose):
            raise ValueError(f"{name} must have finite coordinates")
        robots[name] = pose
    return robots


def include(path, **arguments):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(str(path)), launch_arguments=arguments.items()
    )


def robot_launches(filename, robots, *, with_pose=True, stagger_s=0.0, **arguments):
    """Launch one instance per namespace. Only spawning and auto-seeded AMCL need the pose.

    stagger_s > 0 starts each robot that many seconds after the previous one, so that
    their lifecycle bringups do not all run through DDS discovery at the same moment.
    """
    launch_file = Path(__file__).with_name(filename)
    actions = []
    for index, (name, coords) in enumerate(robots.items()):
        pose = dict(zip(("x", "y", "yaw"), map(str, coords))) if with_pose else {}
        robot = GroupAction(actions=[include(launch_file, robot_name=name, **pose, **arguments)])
        actions.append(TimerAction(period=index * stagger_s, actions=[robot]) if index and stagger_s else robot)
    return actions


def simulation(lab_dir, robots, world_file=""):
    """Start the shared arena, then spawn each robot at its own pose."""
    world = Path(world_file) if world_file else lab_dir / "worlds/arena.world"
    if not world.is_file():
        raise FileNotFoundError(f"No Gazebo world at {world}")
    burger_models = Path(get_package_share_directory("turtlebot3_gazebo")) / "models"
    gazebo = Path(get_package_share_directory("gazebo_ros")) / "launch/gazebo.launch.py"
    model_paths = [str(burger_models), os.environ.get("GAZEBO_MODEL_PATH", "")]
    return [
        SetEnvironmentVariable("GAZEBO_MODEL_PATH", os.pathsep.join(filter(None, model_paths))),
        include(gazebo, world=str(world), gui=LaunchConfiguration("gui")),
        *robot_launches("spawn_robot.launch.py", robots, camera=LaunchConfiguration("camera")),
    ]


def localisation(robots, map_file, stagger_s=0.0, amcl_params_file="", manual=False, use_sim_time=True):
    """Publish the arena map once and localise each robot against it."""
    stop_session = run_path(str(Path(__file__).with_name("amcl.launch.py")))["_stop_session"]
    return [
        Node(
            package="nav2_map_server",
            executable="map_server",
            name="map_server",
            parameters=[{
                "use_sim_time": use_sim_time,
                "yaml_filename": map_file,
                "frame_id": "map",
            }],
            output="screen",
            on_exit=stop_session,
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_map",
            parameters=[{
                "use_sim_time": use_sim_time,
                "autostart": True,
                "node_names": ["map_server"],
                "bond_timeout": 0.0,
                "attempt_respawn_reconnection": False,
            }],
            output="screen",
            on_exit=stop_session,
        ),
        *robot_launches("localise_robot.launch.py", robots, stagger_s=stagger_s,
                        with_pose=not manual, manual_localisation=str(manual).lower(),
                        amcl_params_file=amcl_params_file, use_sim_time=str(use_sim_time).lower()),
    ]


def visualisation(lab_dir, names, directory, camera, use_sim_time, manual=False, official=False):
    from sim_configuration import rviz_configuration

    rviz = directory / "lab8.rviz"
    config = rviz_configuration(lab_dir, names, camera, manual=manual)
    if official:
        config["Visualization Manager"]["Views"]["Current"].update(X=-0.56, Y=1.01, Scale=155)
    rviz.write_text(yaml.safe_dump(config), encoding="utf-8")
    return [
        Node(
            package="rviz2",
            executable="rviz2",
            output="screen",
            arguments=["-d", str(rviz)],
            parameters=[{"use_sim_time": use_sim_time}],
        )
    ]


def launch_component(context):
    lab_dir = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(lab_dir / "scripts"))
    from sim_inputs import NAMES, check_master_available
    from sim_routes import initial_poses

    component = LaunchConfiguration("component").perform(context)
    stagger_s = float(LaunchConfiguration("robot_stagger_s").perform(context) or 0.0)
    if not (math.isfinite(stagger_s) and stagger_s >= 0):
        raise ValueError("robot_stagger_s must be a finite number of seconds >= 0")
    robots_file = LaunchConfiguration("robots_file").perform(context)
    manual = LaunchConfiguration("manual_localisation").perform(context) == "true"
    use_sim_time = LaunchConfiguration("use_sim_time").perform(context) == "true"
    hardware = LaunchConfiguration("robot_names").perform(context)
    if hardware:
        names = hardware.split(",")
        if (component not in ("localise", "rviz") or robots_file or use_sim_time or not manual
                or len(names) not in (2, 3) or len(set(names)) != len(names)
                or any(not re.fullmatch(r"tb_[A-Za-z0-9_]+", n) for n in names)):
            raise ValueError("Hardware requires 2 or 3 distinct tb_ names, manual localisation and wall time")
        robots = dict.fromkeys(names)
        labels = dict(zip("ABC", names))
    elif robots_file:
        robots = robot_poses(robots_file)
        labels = {name: name for name in robots}
    else:
        starts = initial_poses()
        robots = {name: starts[key] for key, name in NAMES.items()}
        labels = NAMES

    runtime = tempfile.TemporaryDirectory(prefix=f"lab8_{component}_")
    directory = Path(runtime.name)
    if component == "sim":
        check_master_available()
        actions = simulation(lab_dir, robots, LaunchConfiguration("world_file").perform(context))
    elif component == "localise":
        actions = localisation(robots, LaunchConfiguration("map_file").perform(context), stagger_s,
                               LaunchConfiguration("amcl_params_file").perform(context), manual, use_sim_time)
    elif component == "nav":
        actions = robot_launches(
            "navigate_robot.launch.py", robots, with_pose=False, stagger_s=stagger_s,
            tuning_file=LaunchConfiguration("tuning_file").perform(context),
        )
    elif component == "rviz":
        camera = LaunchConfiguration("camera").perform(context) == "true"
        official = bool(hardware) and Path(LaunchConfiguration("map_file").perform(context)).name == "physical_arena.yaml"
        actions = visualisation(lab_dir, labels, directory, camera, use_sim_time, manual, official)
    else:
        raise ValueError(f"Unknown launch component: {component}")
    return [
        RegisterEventHandler(
            OnShutdown(on_shutdown=lambda *_: runtime.cleanup())
        ),
        *actions,
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "map_file", default_value=str(Path(__file__).resolve().parents[1] / "maps/arena.yaml")
            ),
            DeclareLaunchArgument("robot_names", default_value="", description="Hardware namespaces in A,B,C order"),
            DeclareLaunchArgument(
                "robots_file", default_value="", description="Simulation robot poses in YAML"
            ),
            DeclareLaunchArgument(
                "tuning_file", default_value="",
                description="Nav2 tuning YAML; empty selects config/nav_tuning.yaml",
            ),
            DeclareLaunchArgument(
                "amcl_params_file", default_value="",
                description="Nav2 AMCL parameters applied after config/amcl_tuning.yaml",
            ),
            DeclareLaunchArgument("manual_localisation", default_value="false", choices=["true", "false"]),
            DeclareLaunchArgument(
                "robot_stagger_s", default_value="0",
                description="Seconds between robots when starting localise and nav (0: all at once)",
            ),
            DeclareLaunchArgument(
                "world_file", default_value="",
                description="Gazebo world; empty selects the Lab 8 arena (worlds/arena.world)",
            ),
            DeclareLaunchArgument(
                "component", choices=["sim", "localise", "nav", "rviz"]
            ),
            DeclareLaunchArgument(
                "gui", default_value="false", choices=["true", "false"]
            ),
            DeclareLaunchArgument(
                "camera", default_value="false", choices=["true", "false"]
            ),
            DeclareLaunchArgument("use_sim_time", default_value="true", choices=["true", "false"]),
            OpaqueFunction(function=launch_component),
        ]
    )
