cmake_minimum_required(VERSION 3.8)
project(arm_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY urdf meshes config launch rviz scripts
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
