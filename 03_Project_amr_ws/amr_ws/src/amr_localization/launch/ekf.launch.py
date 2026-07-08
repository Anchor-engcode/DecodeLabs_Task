"""robot_localization EKF: fuses wheel odometry (/odom) + IMU (/imu) into
/odometry/filtered and the odom -> base_footprint transform."""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    ekf_config = os.path.join(
        get_package_share_directory("amr_localization"), "config", "ekf.yaml")
    return LaunchDescription([
        Node(
            package="robot_localization",
            executable="ekf_node",
            name="ekf_filter_node",
            output="screen",
            parameters=[ekf_config],
        ),
    ])
