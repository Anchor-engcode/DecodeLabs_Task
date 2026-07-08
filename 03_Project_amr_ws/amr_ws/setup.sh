#!/usr/bin/env bash
# One-time system setup on a fresh Ubuntu 22.04 + ROS2 Humble machine.
# Assumes ROS2 Humble itself is already installed
# (https://docs.ros.org/en/humble/Installation.html).
set -e

echo "== Installing required apt packages =="
sudo apt update
sudo apt install -y \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-xacro \
  ros-humble-robot-state-publisher \
  ros-humble-robot-localization \
  ros-humble-nav2-map-server \
  ros-humble-nav2-amcl \
  ros-humble-nav2-lifecycle-manager \
  ros-humble-tf2-ros \
  ros-humble-tf2-tools \
  ros-humble-rviz2 \
  ros-humble-teleop-twist-keyboard \
  ros-humble-rqt-graph \
  python3-colcon-common-extensions \
  python3-numpy \
  python3-yaml \
  python3-pytest

echo "== Done. Build with: =="
echo "  cd $(dirname "$(readlink -f "$0")")"
echo "  colcon build --symlink-install"
echo "  source install/setup.bash"
