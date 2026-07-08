# DecodeLabs Project 1 — 6-DOF Robotic Arm: Kinematics & Path Planning

Industrial-grade ROS 2 workspace implementing the full Project 1 pipeline:
**SolidWorks CAD → URDF/Xacro → ros2_control → Gazebo Classic → MoveIt2
(OMPL/RRTConnect + FCL collision checking) → collision-free pick-and-place**,
plus a from-scratch Python FK/IK stack (DLS with random restarts) and quintic
spline trajectory generation.

Target platform: **Ubuntu 22.04 · ROS 2 Humble · Gazebo Classic 11 · MoveIt2**.

---

## 1. Repository layout

```
decodelabs_arm_ws/
├── docs/SOLIDWORKS_GUIDE.md      # CAD spec: parts, dims, frames, STL export
└── src/
    ├── arm_description/          # URDF/Xacro, meshes, ros2_control, controllers YAML
    │   ├── urdf/                 #   arm.urdf.xacro (+core/materials/control/gazebo)
    │   ├── meshes/visual/        #   STL slots (placeholders shipped; SolidWorks drop-in)
    │   ├── config/arm_controllers.yaml
    │   ├── launch/display.launch.py
    │   └── scripts/generate_placeholder_meshes.py
    ├── arm_gazebo/               # pick_place.world (table + box) + sim launch
    ├── arm_moveit_config/        # SRDF, kinematics, joint_limits, OMPL, controllers, RViz
    ├── arm_bringup/              # sim_bringup.launch.py — the one-command stack
    ├── arm_motion/               # C++: pick_and_place, move_to_pose (MoveGroupInterface)
    └── arm_kinematics/           # Python: FK node, IK node (DLS), quintic trajectory demo
```

Robot: 6R arm, axes **Z-Y-Y-Z-Y-Z**, reach 0.96 m, tool frame `tool0`,
joints `joint_1…joint_6`, planning group `arm`, planning frame `world`.

## 2. Installation (Ubuntu 22.04)

```bash
# ROS 2 Humble (skip if installed) — https://docs.ros.org/en/humble/Installation.html
sudo apt update && sudo apt install -y ros-humble-desktop

# Project dependencies
sudo apt install -y \
  ros-humble-xacro \
  ros-humble-joint-state-publisher-gui \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-controller-manager \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-gazebo-ros2-control \
  ros-humble-moveit \
  ros-humble-moveit-planners-ompl \
  ros-humble-moveit-simple-controller-manager \
  python3-colcon-common-extensions python3-rosdep python3-numpy python3-pytest

# Optional high-success-rate IK solver (see config/kinematics.yaml)
sudo apt install -y ros-humble-trac-ik-kinematics-plugin
```

## 3. Build

```bash
cd decodelabs_arm_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install
source install/setup.bash
```

## 4. Run

**A. URDF sanity view (RViz + joint sliders):**
```bash
ros2 launch arm_description display.launch.py
# with SolidWorks/placeholder meshes:
ros2 launch arm_description display.launch.py use_mesh:=true
```

**B. Full stack — Gazebo + ros2_control + MoveIt2 + RViz:**
```bash
ros2 launch arm_bringup sim_bringup.launch.py
```
In RViz (MotionPlanning panel): drag the interactive marker, *Plan*, *Execute* —
the Gazebo robot follows via the FollowJointTrajectory action.

**C. Collision-free pick-and-place demo (new terminal, sourced):**
```bash
ros2 run arm_motion pick_and_place
```
Adds table + red box to the planning scene, moves to `ready`, executes
pre-grasp → linear approach → attach → retreat → transit → place → detach.

**D. Arbitrary SE(3) goal via MoveIt:**
```bash
ros2 run arm_motion move_to_pose --ros-args \
  -p x:=0.45 -p y:=0.10 -p z:=0.50 -p roll:=3.1416 -p pitch:=0.0 -p yaw:=0.0
```

**E. Pure-Python kinematics stack:**
```bash
ros2 run arm_kinematics fk_node                      # live FK on /fk/tool0_pose
ros2 run arm_kinematics ik_node --ros-args \
  -p x:=0.45 -p z:=0.50 -p roll:=3.1416 -p execute:=true   # DLS IK + quintic execution
ros2 run arm_kinematics trajectory_demo              # multi-segment minimum-jerk spline
```

## 5. Testing

```bash
# FK/IK math (no simulator needed)
colcon test --packages-select arm_kinematics && colcon test-result --verbose
# or directly:
python3 -m pytest src/arm_kinematics/test -q

# URDF validation
xacro src/arm_description/urdf/arm.urdf.xacro > /tmp/arm.urdf && check_urdf /tmp/arm.urdf
```

## 6. Debugging reference

| Symptom | Check / fix |
|---|---|
| Robot spawns limp / falls | `ros2 control list_controllers` — both controllers must be `active`; controller YAML path in `arm_gazebo.xacro` must resolve |
| `Controller ... failed to load` | `sudo apt install ros-humble-gazebo-ros2-control ros-humble-ros2-controllers` |
| move_group: *Unable to identify controllers* | Start order — bringup delays MoveIt 6 s; increase `TimerAction` period on slow machines |
| Plans succeed, execution aborts (PATH_TOLERANCE) | Under-tuned tracking (Project-1 "low P" failure): relax `constraints.*.trajectory` in `arm_controllers.yaml` or lower velocity scaling |
| Violent oscillation in Gazebo | "High-P" failure mode: reduce `max_acceleration` in `joint_limits.yaml`, keep velocity scaling ≤ 0.5 |
| IK fails at a reachable pose | Local-minimum trap — the Python solver auto-restarts; for MoveIt switch KDL → TRAC-IK in `config/kinematics.yaml` |
| No `/joint_states` | Gazebo not running or `joint_state_broadcaster` inactive |
| TF errors / stale transforms | `ros2 run tf2_tools view_frames` — expect `world → base_link → … → tool0`; all sim nodes must run `use_sim_time:=true` |

## 7. SolidWorks integration

Complete CAD workflow (parts, dimensions, joint axes, coordinate systems,
assembly mates, binary-STL export in metres, drop-in replacement of the
shipped placeholder meshes) is specified in **`docs/SOLIDWORKS_GUIDE.md`**.

## 8. License

MIT — see `LICENSE`.
