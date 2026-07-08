# Architecture

## Node graph (navigation, slam mode)

```
Gazebo (maze.world)
  ├─ diff_drive ── /odom ─────────────┐
  ├─ imu ───────── /imu ──────────────┤
  └─ lidar ─────── /scan ──┬──────────┼─────────────┐
                           │          ▼             │
                           │   ekf_filter_node      │
                           │   (odom→base TF)       │
                           ▼                        ▼
                 occupancy_grid_mapper       obstacle_monitor
                           │ /map            /obstacle_alert, /speed_scale
                           ▼                        │
                    astar_planner ◄── /plan_path ── nav_orchestrator ◄─ /goal_pose (RViz)
                           │ /planned_path                ▲
                           ▼                              │ /follower/goal_reached
                     path_follower ── /cmd_vel ──► Gazebo─┘
```

## TF tree

```
map ──(static identity | AMCL)── odom ──(EKF)── base_footprint ── base_link ──┬── lidar_link
                                                                              ├── imu_link
                                                                              ├── wheel_*_link (joint states)
                                                                              └── caster_link
```

## Orchestrator FSM

```
IDLE ──goal──► PLANNING ──plan ok──► FOLLOWING ──goal reached──► IDLE
                 ▲  │ empty plan (retry ≤ 3, else abort)   │
                 │  ▼                                      │
                 └── alert > blocked_timeout (RE-ROUTE) ◄──┘
                     periodic replan every 5 s (silent)
```

## Key design decisions

1. **Single /cmd_vel writer.** Only the follower publishes velocities; the
   monitor publishes advisory signals (`/obstacle_alert`, `/speed_scale`).
   Two publishers on /cmd_vel would fight and produce jerky motion.
2. **Alert gates linear velocity only.** Rotation stays allowed during an
   alert so the robot can turn toward a re-routed path instead of
   deadlocking against the obstacle it is facing.
3. **Planner live-scan overlay.** Recent LiDAR endpoints (≤ 3 m, remembered
   8 s) are stamped into the planning grid. This is the "global + local
   costmap" dual awareness: re-routing works even in amcl mode where the
   static map has never seen the dynamic obstacle.
4. **EKF owns odom→base_footprint.** The Gazebo diff-drive plugin has
   `publish_odom_tf=false`; robot_localization fuses /odom + /imu, so the
   TF tree matches the PDF's state-estimation deliverable.
5. **Optimistic unknown space (slam mode).** `unknown_is_obstacle: false`
   lets A* plan through unmapped territory immediately; discovered walls
   trigger stop → replan. In amcl mode the shipped/saved map is complete so
   the flag rarely matters.
6. **Static dynamic-obstacle model.** The patrolling cylinder is `static`
   and moved via `/gazebo/set_entity_state` — physics never fights the
   scripted pose, while the LiDAR still detects its collision geometry.
7. **No custom interfaces.** `nav_msgs/srv/GetPlan` and `std_srvs/Trigger`
   cover the needs; avoiding rosidl generation keeps the build simple and
   pure-Python.
