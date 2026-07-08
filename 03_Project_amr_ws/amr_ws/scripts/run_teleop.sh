#!/usr/bin/env bash
# Keyboard teleoperation (drive with i/j/k/l, q/z to change speed).
set -e
source /opt/ros/humble/setup.bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
