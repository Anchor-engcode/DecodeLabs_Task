#!/usr/bin/env bash
# Run all unit + integration tests (pure Python - no ROS runtime needed).
set -e
cd "$(dirname "$0")/.."
PYTHONPATH="src/amr_planning:src/amr_mapping:src/amr_control" \
  python3 -m pytest src/amr_planning/test src/amr_mapping/test \
                    src/amr_control/test test -v
