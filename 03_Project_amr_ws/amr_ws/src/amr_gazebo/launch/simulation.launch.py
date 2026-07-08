"""Gazebo Classic 11 + maze world + robot spawn."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_gazebo_ros = get_package_share_directory("gazebo_ros")
    pkg_amr_gazebo = get_package_share_directory("amr_gazebo")
    pkg_amr_description = get_package_share_directory("amr_description")

    world = LaunchConfiguration("world")
    x_pose = LaunchConfiguration("x_pose")
    y_pose = LaunchConfiguration("y_pose")

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, "launch", "gazebo.launch.py")),
        launch_arguments={
            "world": world,
            "verbose": "false",
            "gui": LaunchConfiguration("gui"),
        }.items(),
    )

    description = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_amr_description, "launch",
                         "description.launch.py")),
        launch_arguments={"use_sim_time": "true"}.items(),
    )

    spawn = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        output="screen",
        arguments=["-topic", "robot_description", "-entity", "amr",
                   "-x", x_pose, "-y", y_pose, "-z", "0.05"],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "world",
            default_value=os.path.join(pkg_amr_gazebo, "worlds", "maze.world")),
        DeclareLaunchArgument("gui", default_value="true"),
        DeclareLaunchArgument("x_pose", default_value="-4.0"),
        DeclareLaunchArgument("y_pose", default_value="-4.0"),
        gazebo,
        description,
        spawn,
    ])
