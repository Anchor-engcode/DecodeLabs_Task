#!/usr/bin/env bash
# Launch Gazebo + EKF + occupancy-grid mapper + RViz for a mapping session.
# Drive the robot in a second terminal with ./scripts/run_teleop.sh, then
# save the map with ./scripts/save_map.sh.
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch amr_mapping mapping.launch.py "$@"
