"""Mapping session: Gazebo + EKF + occupancy grid mapper + RViz.

While mapping, map -> odom is a static identity transform; drive the robot
with teleop (scripts/run_teleop.sh) and save with scripts/save_map.sh.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_mapping = get_package_share_directory("amr_mapping")
    pkg_gazebo = get_package_share_directory("amr_gazebo")
    pkg_localization = get_package_share_directory("amr_localization")

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo, "launch", "simulation.launch.py")))

    ekf = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_localization, "launch", "ekf.launch.py")))

    static_map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_map_to_odom",
        output="screen",
        arguments=["--frame-id", "map", "--child-frame-id", "odom"],
        parameters=[{"use_sim_time": True}],
    )

    mapper = Node(
        package="amr_mapping",
        executable="occupancy_grid_mapper",
        name="occupancy_grid_mapper",
        output="screen",
        parameters=[os.path.join(pkg_mapping, "config", "mapper.yaml")],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        arguments=["-d", os.path.join(pkg_mapping, "rviz", "mapping.rviz")],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    return LaunchDescription([
        DeclareLaunchArgument("rviz", default_value="true"),
        simulation,
        ekf,
        static_map_to_odom,
        mapper,
        rviz,
    ])
