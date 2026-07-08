"""Full navigation stack bringup.

Arguments:
    mode:=slam (default) : live occupancy-grid mapper feeds the planner;
                           map -> odom is a static identity transform. The
                           robot plans optimistically through unknown space
                           and re-routes as walls are discovered.
    mode:=amcl           : saved map (map_server) + AMCL localization.
    map:=<path.yaml>     : map for amcl mode (default: shipped ground-truth).
    dynamic_obstacle:=true|false (default false): spawn the patrolling red
                           cylinder to demo stop / re-route.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription,
                            TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    pkg_nav = get_package_share_directory("amr_navigation")
    pkg_gazebo = get_package_share_directory("amr_gazebo")
    pkg_mapping = get_package_share_directory("amr_mapping")
    pkg_planning = get_package_share_directory("amr_planning")
    pkg_control = get_package_share_directory("amr_control")
    pkg_localization = get_package_share_directory("amr_localization")

    mode = LaunchConfiguration("mode")
    is_slam = IfCondition(PythonExpression(["'", mode, "' == 'slam'"]))
    is_amcl = IfCondition(PythonExpression(["'", mode, "' == 'amcl'"]))

    simulation = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo, "launch", "simulation.launch.py")))

    ekf = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_localization, "launch", "ekf.launch.py")))

    # --- mode: slam -------------------------------------------------------
    static_map_to_odom = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="static_map_to_odom",
        output="screen",
        arguments=["--frame-id", "map", "--child-frame-id", "odom"],
        parameters=[{"use_sim_time": True}],
        condition=is_slam,
    )
    mapper = Node(
        package="amr_mapping",
        executable="occupancy_grid_mapper",
        name="occupancy_grid_mapper",
        output="screen",
        parameters=[os.path.join(pkg_mapping, "config", "mapper.yaml")],
        condition=is_slam,
    )

    # --- mode: amcl -------------------------------------------------------
    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_localization, "launch",
                         "localization.launch.py")),
        launch_arguments={"map": LaunchConfiguration("map")}.items(),
        condition=is_amcl,
    )

    # --- planning / control / orchestration --------------------------------
    planner = Node(
        package="amr_planning",
        executable="astar_planner",
        name="astar_planner",
        output="screen",
        parameters=[os.path.join(pkg_planning, "config", "planner.yaml")],
    )
    follower = Node(
        package="amr_control",
        executable="path_follower",
        name="path_follower",
        output="screen",
        parameters=[os.path.join(pkg_control, "config", "control.yaml")],
    )
    monitor = Node(
        package="amr_control",
        executable="obstacle_monitor",
        name="obstacle_monitor",
        output="screen",
        parameters=[os.path.join(pkg_control, "config", "control.yaml")],
    )
    orchestrator = Node(
        package="amr_navigation",
        executable="nav_orchestrator",
        name="nav_orchestrator",
        output="screen",
        parameters=[os.path.join(pkg_nav, "config", "orchestrator.yaml")],
    )

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        arguments=["-d", os.path.join(pkg_nav, "rviz", "navigation.rviz")],
        parameters=[{"use_sim_time": True}],
        condition=IfCondition(LaunchConfiguration("rviz")),
    )

    # --- optional dynamic obstacle ----------------------------------------
    obstacle_sdf = os.path.join(
        pkg_gazebo, "models", "dynamic_obstacle", "model.sdf")
    spawn_obstacle = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        output="screen",
        arguments=["-file", obstacle_sdf, "-entity", "dynamic_obstacle",
                   "-x", "3.75", "-y", "0.0", "-z", "0.0"],
    )
    mover = Node(
        package="amr_gazebo",
        executable="obstacle_mover",
        name="obstacle_mover",
        output="screen",
        parameters=[{
            "use_sim_time": True,
            "entity_name": "dynamic_obstacle",
            "start_xy": [3.75, 0.0],
            "end_xy": [3.75, 3.0],
            "period_s": 14.0,
        }],
    )
    dynamic_group = TimerAction(
        period=6.0,  # let Gazebo finish loading first
        actions=[spawn_obstacle, mover],
        condition=IfCondition(LaunchConfiguration("dynamic_obstacle")),
    )

    default_map = os.path.join(pkg_localization, "maps", "maze.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="slam",
                              description="slam | amcl"),
        DeclareLaunchArgument("map", default_value=default_map),
        DeclareLaunchArgument("dynamic_obstacle", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        simulation,
        ekf,
        static_map_to_odom,
        mapper,
        localization,
        planner,
        follower,
        monitor,
        orchestrator,
        rviz,
        dynamic_group,
    ])
