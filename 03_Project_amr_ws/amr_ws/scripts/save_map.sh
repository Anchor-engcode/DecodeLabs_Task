#!/usr/bin/env bash
# Save the current map via the mapper's /save_map service and copy the
# PGM+YAML pair into src/amr_localization/maps so amcl mode can use it
# after a rebuild (colcon build --symlink-install makes it immediate).
set -e
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source install/setup.bash

echo "== Calling /save_map =="
ros2 service call /save_map std_srvs/srv/Trigger

SRC_DIR="$HOME/amr_maps"
DST_DIR="src/amr_localization/maps"
if [[ -f "$SRC_DIR/maze.pgm" && -f "$SRC_DIR/maze.yaml" ]]; then
  cp -v "$SRC_DIR/maze.pgm" "$SRC_DIR/maze.yaml" "$DST_DIR/"
  echo "== Map copied to $DST_DIR (rebuild or use --symlink-install) =="
else
  echo "!! Expected $SRC_DIR/maze.{pgm,yaml} not found - check mapper logs."
fi
