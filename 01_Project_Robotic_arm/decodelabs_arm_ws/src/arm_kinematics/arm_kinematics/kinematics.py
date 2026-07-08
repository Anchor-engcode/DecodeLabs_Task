"""Analytical model of the DecodeLabs D6A 6-DOF arm.

The chain below mirrors the URDF (arm_core.xacro) exactly:

    T_world_tool0(q) = Tz(0.10)·Rz(q1) · Tz(0.05)·Ry(q2) · Tz(0.40)·Ry(q3)
                     · Tz(0.35)·Rz(q4) · Tz(0.08)·Ry(q5) · Tz(0.07)·Rz(q6)
                     · Tz(0.06)

Forward Kinematics : deterministic, one unique pose per joint vector.
Inverse Kinematics : Damped Least Squares (Levenberg–Marquardt style) on the
6-D pose error, with joint-limit clamping and random restarts to escape the
local-minima trap described in the Project 1 brief (det(J) -> 0 near
singularities, clamping breaks the descent direction).
"""

import numpy as np

# ---------------------------------------------------------------------------
# Model constants — keep in sync with arm_core.xacro
# ---------------------------------------------------------------------------
JOINT_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

# Fixed +Z translation that precedes each joint rotation (metres).
LINK_OFFSETS = np.array([0.10, 0.05, 0.40, 0.35, 0.08, 0.07])
TOOL_OFFSET = 0.06  # wrist_3 -> tool0

# Rotation axis of each joint in its own child frame.
JOINT_AXES = ['z', 'y', 'y', 'z', 'y', 'z']

JOINT_LIMITS_LOWER = np.array([-3.1416, -2.0944, -2.6180, -3.1416, -2.0944, -3.1416])
JOINT_LIMITS_UPPER = np.array([3.1416, 2.0944, 2.6180, 3.1416, 2.0944, 3.1416])

N_JOINTS = 6


# ---------------------------------------------------------------------------
# Elementary transforms
# ---------------------------------------------------------------------------
def _rot_x(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


_AXIS_ROT = {'x': _rot_x, 'y': _rot_y, 'z': _rot_z}


def _homog(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def rpy_to_matrix(roll, pitch, yaw):
    """Extrinsic X-Y-Z (ROS convention) RPY -> rotation matrix."""
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def matrix_to_quaternion(R):
    """Rotation matrix -> quaternion (x, y, z, w), robust for all traces."""
    tr = np.trace(R)
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w])


# ---------------------------------------------------------------------------
# Forward Kinematics
# ---------------------------------------------------------------------------
def forward_kinematics(q):
    """Return the 4x4 homogeneous transform world -> tool0 for joint vector q."""
    q = np.asarray(q, dtype=float)
    if q.shape != (N_JOINTS,):
        raise ValueError(f'expected {N_JOINTS} joint values, got {q.shape}')

    T = np.eye(4)
    for offset, axis, qi in zip(LINK_OFFSETS, JOINT_AXES, q):
        T = T @ _homog(np.eye(3), [0.0, 0.0, offset])
        T = T @ _homog(_AXIS_ROT[axis](qi), [0.0, 0.0, 0.0])
    T = T @ _homog(np.eye(3), [0.0, 0.0, TOOL_OFFSET])
    return T


# ---------------------------------------------------------------------------
# Differential kinematics
# ---------------------------------------------------------------------------
def _orientation_error(R_desired, R_current):
    """Small-angle rotation error vector e such that R_desired ≈ exp([e]x)·R_current."""
    R_err = R_desired @ R_current.T
    return 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ])


def pose_error(T_desired, T_current):
    """6-D task-space error: [position(3); orientation(3)]."""
    e = np.zeros(6)
    e[:3] = T_desired[:3, 3] - T_current[:3, 3]
    e[3:] = _orientation_error(T_desired[:3, :3], T_current[:3, :3])
    return e


def jacobian(q, eps=1e-6):
    """Numerical 6xN geometric Jacobian (central differences on the FK model)."""
    q = np.asarray(q, dtype=float)
    J = np.zeros((6, N_JOINTS))
    T0 = forward_kinematics(q)
    for i in range(N_JOINTS):
        dq = np.zeros(N_JOINTS)
        dq[i] = eps
        T_plus = forward_kinematics(q + dq)
        T_minus = forward_kinematics(q - dq)
        J[:3, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2.0 * eps)
        J[3:, i] = (
            _orientation_error(T_plus[:3, :3], T0[:3, :3])
            - _orientation_error(T_minus[:3, :3], T0[:3, :3])
        ) / (2.0 * eps)
    return J


# ---------------------------------------------------------------------------
# Inverse Kinematics — Damped Least Squares with random restarts
# ---------------------------------------------------------------------------
def inverse_kinematics(
    T_desired,
    q_seed=None,
    position_tolerance=1e-4,
    orientation_tolerance=1e-3,
    max_iterations=300,
    damping=0.05,
    max_restarts=10,
    rng_seed=42,
):
    """Solve q such that FK(q) == T_desired.

    Returns (q, success). On failure, q is the best attempt found.

    dq = Jᵀ (J Jᵀ + λ² I)⁻¹ e     — damped pseudo-inverse keeps the update
    bounded as det(J·Jᵀ) -> 0 near singularities. If an attempt stalls in a
    local minimum (typically after joint-limit clamping breaks the descent
    direction), the solver restarts from a random configuration.
    """
    T_desired = np.asarray(T_desired, dtype=float)
    rng = np.random.default_rng(rng_seed)

    if q_seed is None:
        q_seed = np.zeros(N_JOINTS)

    best_q = np.array(q_seed, dtype=float)
    best_err = np.inf

    for attempt in range(max_restarts + 1):
        if attempt == 0:
            q = np.array(q_seed, dtype=float)
        else:
            q = rng.uniform(JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)

        lam2 = damping * damping

        for _ in range(max_iterations):
            T_cur = forward_kinematics(q)
            e = pose_error(T_desired, T_cur)

            pos_err = np.linalg.norm(e[:3])
            ori_err = np.linalg.norm(e[3:])
            total = pos_err + ori_err
            if total < best_err:
                best_err = total
                best_q = q.copy()

            if pos_err < position_tolerance and ori_err < orientation_tolerance:
                return q, True

            J = jacobian(q)
            JJt = J @ J.T + lam2 * np.eye(6)
            dq = J.T @ np.linalg.solve(JJt, e)

            # Trust-region style step limit for stability.
            step = np.linalg.norm(dq)
            if step > 0.5:
                dq *= 0.5 / step

            q = q + dq
            # Joint-limit clamping (the "Local Minima Trap" trigger).
            q = np.clip(q, JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER)

    return best_q, False


def make_target(x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    """Convenience builder for an SE(3) target from XYZ + RPY."""
    return _homog(rpy_to_matrix(roll, pitch, yaw), [x, y, z])
