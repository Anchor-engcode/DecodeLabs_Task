"""MoveIt2 bringup: move_group node + (optional) RViz2 with MotionPlanning.

All MoveIt parameters are assembled explicitly here so the pipeline is fully
transparent: robot_description, SRDF, kinematics, joint limits, OMPL pipeline,
trajectory execution and the simple controller manager.
"""
import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def load_file(package_name, relative_path):
    path = os.path.join(get_package_share_directory(package_name), relative_path)
    with open(path, 'r') as f:
        return f.read()


def load_yaml(package_name, relative_path):
    path = os.path.join(get_package_share_directory(package_name), relative_path)
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def generate_launch_description():
    use_rviz = LaunchConfiguration('use_rviz')

    desc_pkg = get_package_share_directory('arm_description')
    moveit_pkg = get_package_share_directory('arm_moveit_config')

    # --- robot_description (URDF from xacro) ---
    xacro_file = os.path.join(desc_pkg, 'urdf', 'arm.urdf.xacro')
    robot_description = {
        'robot_description': xacro.process_file(xacro_file).toxml()
    }

    # --- robot_description_semantic (SRDF) ---
    robot_description_semantic = {
        'robot_description_semantic': load_file('arm_moveit_config', 'config/arm.srdf')
    }

    # --- kinematics ---
    robot_description_kinematics = {
        'robot_description_kinematics': load_yaml('arm_moveit_config', 'config/kinematics.yaml')
    }

    # --- joint limits used by time parameterization ---
    robot_description_planning = {
        'robot_description_planning': load_yaml('arm_moveit_config', 'config/joint_limits.yaml')
    }

    # --- OMPL planning pipeline ---
    ompl_planning_pipeline = {
        'planning_pipelines': ['ompl'],
        'default_planning_pipeline': 'ompl',
        'ompl': {
            'planning_plugin': 'ompl_interface/OMPLPlanner',
            'request_adapters': (
                'default_planner_request_adapters/AddTimeOptimalParameterization '
                'default_planner_request_adapters/ResolveConstraintFrames '
                'default_planner_request_adapters/FixWorkspaceBounds '
                'default_planner_request_adapters/FixStartStateBounds '
                'default_planner_request_adapters/FixStartStateCollision '
                'default_planner_request_adapters/FixStartStatePathConstraints'
            ),
            'start_state_max_bounds_error': 0.1,
        },
    }
    ompl_planning_pipeline['ompl'].update(
        load_yaml('arm_moveit_config', 'config/ompl_planning.yaml'))

    # --- controller manager bridge to ros2_control ---
    moveit_controllers = {
        'moveit_simple_controller_manager':
            load_yaml('arm_moveit_config', 'config/moveit_controllers.yaml')
            ['moveit_simple_controller_manager'],
        'moveit_controller_manager':
            'moveit_simple_controller_manager/MoveItSimpleControllerManager',
    }

    trajectory_execution = {
        'moveit_manage_controllers': True,
        'trajectory_execution.allowed_execution_duration_scaling': 2.0,
        'trajectory_execution.allowed_goal_duration_margin': 1.0,
        'trajectory_execution.allowed_start_tolerance': 0.05,
    }

    planning_scene_monitor = {
        'publish_planning_scene': True,
        'publish_geometry_updates': True,
        'publish_state_updates': True,
        'publish_transforms_updates': True,
        'monitor_dynamics': False,
    }

    move_group_node = Node(
        package='moveit_ros_move_group',
        executable='move_group',
        output='screen',
        parameters=[
            robot_description,
            robot_description_semantic,
            robot_description_kinematics,
            robot_description_planning,
            ompl_planning_pipeline,
            trajectory_execution,
            moveit_controllers,
            planning_scene_monitor,
            {'use_sim_time': True},
        ],
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        arguments=['-d', os.path.join(moveit_pkg, 'config', 'moveit.rviz')],
        parameters=[
            robot_description,
            robot_description_semantic,
            robot_description_kinematics,
            robot_description_planning,
            ompl_planning_pipeline,
            {'use_sim_time': True},
        ],
        condition=IfCondition(use_rviz),
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true',
                              description='Start RViz2 with the MotionPlanning plugin'),
        move_group_node,
        rviz_node,
    ])
