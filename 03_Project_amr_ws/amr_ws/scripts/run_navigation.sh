#!/usr/bin/env bash
# Launch the full navigation stack.
#   ./scripts/run_navigation.sh                    # slam mode (live map)
#   ./scripts/run_navigation.sh amcl               # saved map + AMCL
#   ./scripts/run_navigation.sh slam dynamic       # + patrolling obstacle
#   ./scripts/run_navigation.sh amcl dynamic
# Then set a goal in RViz with the '2D Goal Pose' tool.
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source install/setup.bash

MODE="${1:-slam}"
DYN="false"
[[ "${2:-}" == "dynamic" ]] && DYN="true"

ros2 launch amr_navigation navigation.launch.py "mode:=${MODE}" "dynamic_obstacle:=${DYN}"
