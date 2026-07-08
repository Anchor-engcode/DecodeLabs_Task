# SolidWorks → URDF Workflow — DecodeLabs D6A 6-DOF Arm

This document specifies exactly what to model in SolidWorks so the CAD matches
the kinematics already encoded in `arm_description/urdf/arm_core.xacro`.
The ROS side works out of the box with primitive geometry; the CAD replaces
only the *visual appearance*.

---

## 1. Robot architecture

Articulated 6R industrial arm, spherical-adjacent wrist, axis pattern
**Z–Y–Y–Z–Y–Z** (yaw / pitch / pitch / roll / pitch / roll).
Total reach from joint_2: **0.96 m**. Zero pose: fully vertical, tool flange
(tool0) at z = **1.110 m** above the floor.

## 2. Parts to design (7 parts, one per link)

Model every part with its **own origin at the link's proximal joint axis**,
Z-axis pointing toward the next joint. Work in **MMGS**, design in mm, export in m.

| # | Part file            | URDF link        | Envelope (Ø × L, mm) | Function |
|---|----------------------|------------------|----------------------|----------|
| 1 | `base_link.sldprt`   | `base_link`      | Ø180 × 100           | Floor-bolted pedestal; joint_1 axis exits top face |
| 2 | `shoulder_link.sldprt`| `shoulder_link` | Ø140 × 50            | Yaw turret between joint_1 and joint_2 |
| 3 | `upper_arm_link.sldprt`| `upper_arm_link`| Ø100 × 400          | Main boom, joint_2 → joint_3 |
| 4 | `forearm_link.sldprt`| `forearm_link`   | Ø90 × 350            | joint_3 → joint_4 |
| 5 | `wrist_1_link.sldprt`| `wrist_1_link`   | Ø80 × 80             | Wrist roll housing |
| 6 | `wrist_2_link.sldprt`| `wrist_2_link`   | Ø80 × 70             | Wrist pitch housing |
| 7 | `wrist_3_link.sldprt`| `wrist_3_link`   | Ø70 × 60             | Tool flange body; distal face is the ISO 9787 `tool0` flange |

You may add motor bosses, fillets and cable channels freely — only the joint
axis locations and the lengths in the table above are kinematically binding.

## 3. Joint table (must match URDF exactly)

| Joint | Parent → Child | Offset along parent +Z | Axis | Limits (rad) |
|-------|----------------|------------------------|------|--------------|
| joint_1 | base_link → shoulder_link      | 100 mm | Z | ±3.1416 |
| joint_2 | shoulder_link → upper_arm_link | 50 mm  | Y | ±2.0944 |
| joint_3 | upper_arm_link → forearm_link  | 400 mm | Y | ±2.6180 |
| joint_4 | forearm_link → wrist_1_link    | 350 mm | Z | ±3.1416 |
| joint_5 | wrist_1_link → wrist_2_link    | 80 mm  | Y | ±2.0944 |
| joint_6 | wrist_2_link → wrist_3_link    | 70 mm  | Z | ±3.1416 |
| tool0 (fixed) | wrist_3_link → tool0     | 60 mm  | —  | —       |

## 4. Coordinate systems and axes in SolidWorks

For **each part**, create (Insert → Reference Geometry):

1. **Coordinate System** named `CS_<link_name>` at the proximal joint axis,
   Z along the joint axis, X toward the robot front (world +X at zero pose).
2. **Axis** named `AXIS_<joint_name>` coincident with that Z (used by mates
   and by the URDF exporter).

In the **assembly** (`d6a_arm.sldasm`):
- Insert `base_link` first and mate it *Fixed* to the assembly origin.
- Mate each child with a **Concentric** mate (child joint axis ↔ parent joint
  axis) plus a **Coincident** mate on the joint interface planes. Leave the
  rotation DOF free — that free rotation *is* the revolute joint.
- Verify: dragging each body rotates only about the intended axis; at the
  assembly zero the arm is perfectly vertical.

## 5. STL export settings (per part)

`File → Save As → STL → Options`:

| Setting | Value |
|---|---|
| Output format | **Binary** |
| Unit | **Meters** ← critical: URDF meshes use `scale="1 1 1"` |
| Resolution | Custom — Deviation ≤ 0.01 mm, Angle ≤ 5° |
| "Do not translate STL output data to positive space" | **Checked** |
| Output coordinate system | **`CS_<link_name>`** of that part |

Because the URDF applies the visual at `xyz="0 0 L/2"`, export with the mesh
**centred**: either place `CS_<link_name>` at mid-length, or (simpler) keep it
at the proximal face and change that link's visual `<origin>` to `xyz="0 0 0"`.
The shipped placeholder meshes are centred, matching the current origins.

File names must be exactly:
`base_link.stl, shoulder_link.stl, upper_arm_link.stl, forearm_link.stl,
wrist_1_link.stl, wrist_2_link.stl, wrist_3_link.stl`

## 6. Drop-in integration

```bash
cp *.stl <ws>/src/arm_description/meshes/visual/
colcon build --packages-select arm_description
ros2 launch arm_description display.launch.py use_mesh:=true
ros2 launch arm_bringup sim_bringup.launch.py            # collisions stay primitive (fast FCL)
```

Collision geometry intentionally remains primitive cylinders — industry
practice: simplified collision + detailed visual = fast, robust planning.

## 7. Optional: full auto-export with sw2urdf

With the [SolidWorks-to-URDF exporter](http://wiki.ros.org/sw_urdf_exporter)
installed: Tools → Export as URDF → define the 7 links using the coordinate
systems/axes from §4, name joints `joint_1…joint_6`. The exporter produces a
ROS1-style package; keep only its `meshes/` folder and copy the STLs as in §6 —
this repository's URDF, ros2_control and MoveIt configs remain authoritative.

## 8. Mass properties cross-check

`Tools → Evaluate → Mass Properties` per part; compare with URDF inertials
(4.0 / 2.5 / 3.5 / 2.5 / 1.2 / 1.0 / 0.6 kg, solid-cylinder inertia about the
centroid). If your CAD masses differ by more than ~20 %, update the
`cylinder_inertial` calls in `arm_core.xacro` — Gazebo PID stability depends
on realistic inertia.
