cmake_minimum_required(VERSION 3.8)
project(arm_motion)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(shape_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

add_executable(pick_and_place src/pick_and_place.cpp)
ament_target_dependencies(pick_and_place
  rclcpp moveit_ros_planning_interface moveit_msgs geometry_msgs shape_msgs tf2 tf2_geometry_msgs)

add_executable(move_to_pose src/move_to_pose.cpp)
ament_target_dependencies(move_to_pose
  rclcpp moveit_ros_planning_interface moveit_msgs geometry_msgs shape_msgs tf2 tf2_geometry_msgs)

install(TARGETS pick_and_place move_to_pose
  DESTINATION lib/${PROJECT_NAME})

ament_package()
