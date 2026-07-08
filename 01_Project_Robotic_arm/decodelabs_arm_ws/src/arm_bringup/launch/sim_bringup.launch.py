"""One-command full stack:
Gazebo Classic + ros2_control + MoveIt2 move_group + RViz2 (MotionPlanning)."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    gazebo_pkg = get_package_share_directory('arm_gazebo')
    moveit_pkg = get_package_share_directory('arm_moveit_config')

    use_rviz = LaunchConfiguration('use_rviz')

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_pkg, 'launch', 'gazebo.launch.py')),
    )

    # Give Gazebo + controller spawners time to come up before move_group
    # tries to connect to /arm_controller/follow_joint_trajectory.
    moveit = TimerAction(
        period=6.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(moveit_pkg, 'launch', 'moveit.launch.py')),
                launch_arguments={'use_rviz': use_rviz}.items(),
            )
        ],
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        gazebo,
        moveit,
    ])
