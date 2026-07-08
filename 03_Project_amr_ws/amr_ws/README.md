# DecodeLabs Project 3 — Autonomous Mobile Robot (AMR) Navigation

A complete ROS2 workspace implementing autonomous maze navigation: LiDAR
occupancy-grid mapping, custom A* path planning, and dynamic obstacle
stop / re-route logic, in Gazebo Classic 11 on **Ubuntu 22.04 + ROS2 Humble**.

Everything (mapping, planning, control) is written from scratch in Python —
no Nav2 planner/controller is used. Nav2 components appear only as
infrastructure (map_server, AMCL, lifecycle manager) plus robot_localization
for EKF sensor fusion, matching the project deliverables.

---

## PDF requirement mapping

| PDF requirement | Where it is implemented |
|---|---|
| Process simulated LiDAR (LaserScan) into a 2D Occupancy Grid | `amr_mapping/grid_core.py` (log-odds Bayes update + Bresenham ray tracing), `occupancy_grid_mapper.py` node |
| Implement A*/Dijkstra to compute the shortest route | `amr_planning/astar_core.py` (priority-queue A*, Manhattan default, Euclidean and `zero` = Dijkstra selectable), `planner_node.py` |
| Obstacle avoidance: stop or re-route on unexpected objects | `amr_control/obstacle_monitor_node.py` (stop + tanh deceleration), `amr_navigation/nav_orchestrator_node.py` (re-route FSM), planner live-scan overlay |
| Configure state estimation (EKF fusing IMU + wheel odometry) | `amr_localization/config/ekf.yaml` (robot_localization, `odom -> base_footprint`) |
| A* on a discrete 2D array **strictly with Manhattan heuristic** | `planner.yaml`: `heuristic: manhattan`, `allow_diagonal: false` (4-connected grid, where Manhattan is exact) |
| Proximity error → safe Twist with smooth deceleration `v = v_max·tanh(error)` | `obstacle_monitor_node.py` publishes `/speed_scale = tanh(gain·(clearance − stop_distance))`; the follower multiplies its nominal speed by it |
| Grid semantics −1 / 0 / 100, inflated costmap, TF tree `map→odom→base_link` | `grid_core.py`, `inflation.py`, launch files (EKF publishes `odom→base_footprint`; `map→odom` from static identity in slam mode or AMCL in amcl mode) |

## Workspace layout

```
amr_ws/
├── src/
│   ├── amr_description/    URDF/Xacro robot (diff drive, LiDAR, IMU)
│   ├── amr_gazebo/         maze world, dynamic obstacle model + mover node
│   ├── amr_mapping/        occupancy grid mapper (+ map save/load, tests)
│   ├── amr_localization/   EKF + AMCL configs, shipped ground-truth map
│   ├── amr_planning/       A* core, inflation, planner node (+ tests)
│   ├── amr_control/        pure-pursuit follower, obstacle monitor (+ tests)
│   └── amr_navigation/     orchestrator FSM, full bringup launch, RViz cfg
├── scripts/                run_mapping / run_teleop / save_map /
│                           run_navigation / run_tests
├── test/                   workspace integration tests (maze plannability)
├── docs/ARCHITECTURE.md    node graph, topics, FSM, design decisions
├── setup.sh                installs all apt dependencies
└── requirements.txt
```

## 1. Install (fresh Ubuntu 22.04 + ROS2 Humble)

```bash
# copy this folder to ~/amr_ws (or clone), then:
cd ~/amr_ws
./setup.sh                      # installs gazebo_ros_pkgs, xacro, nav2 bits...
```

## 2. Build

```bash
cd ~/amr_ws
colcon build --symlink-install
source install/setup.bash
```

`--symlink-install` is recommended so edited configs/maps apply without a
rebuild.

## 3. Run

### Quick demo (recommended first run) — SLAM-live navigation
```bash
./scripts/run_navigation.sh              # mode: slam
```
Gazebo opens the maze with the robot at (−4, −4); RViz opens with the live
map. Use RViz **2D Goal Pose** and click near (4, 4). The robot plans
optimistically through unknown space, discovers walls with its LiDAR, stops
when blocked and re-routes until it reaches the goal.

### Stop / re-route demo — dynamic obstacle
```bash
./scripts/run_navigation.sh slam dynamic
```
A red cylinder patrols the corridor near (3.75, 0→3). When it blocks the
robot's front sector: the robot smoothly decelerates (tanh law), stops, and
if the obstacle stays longer than `blocked_timeout_s` (3 s) it re-plans
around it. If the obstacle moves away sooner, the robot simply resumes.

### Classic two-phase workflow — map first, then localize
```bash
# Terminal 1: mapping session
./scripts/run_mapping.sh
# Terminal 2: drive around until the map looks complete
./scripts/run_teleop.sh
# Terminal 3: save the map (writes ~/amr_maps and copies into the package)
./scripts/save_map.sh
# stop terminal 1, then navigate on YOUR saved map with AMCL:
./scripts/run_navigation.sh amcl
```
`amcl` mode works out of the box even before you map anything — a
ground-truth map generated from the exact maze geometry ships in
`src/amr_localization/maps/`.

### Tests (no ROS runtime required)
```bash
./scripts/run_tests.sh          # 29 unit + integration tests
```

## Topics & services

| Name | Type | Producer → Consumer |
|---|---|---|
| `/scan` | sensor_msgs/LaserScan | Gazebo LiDAR → mapper, planner overlay, monitor |
| `/odom` | nav_msgs/Odometry | Gazebo diff drive → EKF |
| `/imu` | sensor_msgs/Imu | Gazebo IMU → EKF |
| `/odometry/filtered` | nav_msgs/Odometry | EKF (also publishes `odom→base_footprint` TF) |
| `/map` | nav_msgs/OccupancyGrid | mapper (slam) or map_server (amcl) → planner, RViz |
| `/goal_pose` | geometry_msgs/PoseStamped | RViz 2D Goal Pose → orchestrator |
| `/plan_path` | nav_msgs/srv/GetPlan | orchestrator → planner |
| `/planned_path` | nav_msgs/Path | planner → follower, RViz |
| `/obstacle_alert` | std_msgs/Bool | monitor → follower (gate v), orchestrator (re-route timer) |
| `/speed_scale` | std_msgs/Float32 | monitor → follower (tanh deceleration) |
| `/cmd_vel` | geometry_msgs/Twist | follower → Gazebo (single writer) |
| `/follower/goal_reached` | std_msgs/Bool | follower → orchestrator |
| `/nav_state` | std_msgs/String | orchestrator (IDLE/PLANNING/FOLLOWING) |
| `/save_map` | std_srvs/srv/Trigger | you / save_map.sh → mapper |

## Tuning cheat-sheet

| What you want | Change |
|---|---|
| Compare heuristics (deck benchmark) | `amr_planning/config/planner.yaml` → `heuristic: manhattan\|euclidean\|zero`; nodes-expanded + time are logged per plan |
| Wider safety margin around walls | `inflation_radius_m` (planner.yaml) |
| Earlier / softer braking | `safe_distance_m`, `tanh_gain` (control.yaml) |
| More / less patient before re-routing | `blocked_timeout_s` (orchestrator.yaml) |
| Faster robot | `v_max`, `w_max` (control.yaml) |
| Map size / resolution | mapper.yaml (grid) — keep planner and map consistent |
| Obstacle patrol route/speed | `start_xy`, `end_xy`, `period_s` in `navigation.launch.py` |

## Troubleshooting

- **Gazebo opens but no robot** — first Gazebo start downloads `sun` /
  `ground_plane` models; wait, or pre-run `gazebo` once with internet.
- **`spawn_entity.py` service timeout** — Gazebo was slow to start; relaunch.
  A stale `gzserver` from a crashed session also causes this:
  `killall -9 gzserver gzclient`.
- **Robot visible in RViz but everything at origin / TF errors** — give the
  EKF a second to start publishing `odom→base_footprint`; check
  `ros2 run tf2_tools view_frames`.
- **"plan request but no map received yet"** — in amcl mode the lifecycle
  manager takes a few seconds to activate map_server; in slam mode the mapper
  publishes after the first scan.
- **Planner logs `goal unreachable`** — the goal was clicked inside a wall
  or inflated zone and no free cell exists within `nearest_free_search_m`;
  click a bit further from the wall.
- **Robot stops and never moves again near an obstacle** — expected for up
  to `blocked_timeout_s`; then it re-plans. If every route is physically
  blocked it aborts after `max_plan_attempts`.

## Submission checklist

- [x] Occupancy grid built from LaserScan (−1/0/100 semantics, log-odds)
- [x] Custom A* with Manhattan heuristic on a discrete 2D array (+ Euclidean
      and Dijkstra baselines, per-plan benchmark logging)
- [x] Obstacle inflation ("margin constraint") before planning
- [x] EKF state estimation fusing wheel odometry + IMU (robot_localization)
- [x] TF tree `map → odom → base_footprint → base_link → sensors`
- [x] Smooth tanh deceleration + full stop + re-route on persistent blockage
- [x] Dynamic obstacle simulation (patrolling cylinder)
- [x] Mapping / saved-map(AMCL) / live(SLAM) workflows, RViz configs
- [x] 29 automated tests (`./scripts/run_tests.sh`)
