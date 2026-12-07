"""Connect explore_lite to the live map, robot frame and Nav2 action."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    robot_name = LaunchConfiguration("robot_name")
    use_sim_time = LaunchConfiguration("use_sim_time")

    # Keep Explore's pause and status topics namespaced while reaching root Nav2.
    action_prefix = "navigate_to_pose/_action"
    action_endpoints = ("send_goal", "get_result", "cancel_goal", "feedback", "status")

    return LaunchDescription([
        DeclareLaunchArgument("robot_name", description="Full robot namespace, e.g. tb_ada"),
        DeclareLaunchArgument("use_sim_time", default_value="true", choices=["true", "false"]),
        Node(
            package="explore_lite",
            executable="explore",
            name="explore_node",
            namespace=robot_name,
            output="screen",
            parameters=[{
                "use_sim_time": ParameterValue(use_sim_time, value_type=bool),
                # Frontier detection needs free cells adjacent to unknown space.
                # Use the SLAM map before Nav2 applies obstacle inflation.
                "costmap_topic": "/map",
                "costmap_updates_topic": "/map_updates",
                "robot_base_frame": ParameterValue([robot_name, "/base_footprint"], value_type=str),
                "visualize": True,
                "return_to_init": False,
            }],
            remappings=[
                (f"{action_prefix}/{endpoint}", f"/{action_prefix}/{endpoint}")
                for endpoint in action_endpoints
            ],
        ),
    ])
