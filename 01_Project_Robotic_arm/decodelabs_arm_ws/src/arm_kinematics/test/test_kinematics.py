"""Unit tests for the pure-Python FK/IK model (no ROS required).

Run standalone:  python3 -m pytest src/arm_kinematics/test -q
Run via colcon:  colcon test --packages-select arm_kinematics
"""
import numpy as np
import pytest

from arm_kinematics.kinematics import (JOINT_LIMITS_LOWER, JOINT_LIMITS_UPPER,
                                       N_JOINTS, forward_kinematics,
                                       inverse_kinematics, make_target,
                                       pose_error)

TOTAL_HEIGHT = 0.10 + 0.05 + 0.40 + 0.35 + 0.08 + 0.07 + 0.06  # 1.110 m


def test_fk_zero_pose():
    T = forward_kinematics(np.zeros(N_JOINTS))
    assert np.allclose(T[:3, 3], [0.0, 0.0, TOTAL_HEIGHT], atol=1e-9)
    assert np.allclose(T[:3, :3], np.eye(3), atol=1e-9)


def test_fk_shoulder_90deg():
    # joint_2 = +90 deg pitches everything above the shoulder onto +X.
    q = np.array([0.0, np.pi / 2, 0.0, 0.0, 0.0, 0.0])
    T = forward_kinematics(q)
    expected_x = 0.40 + 0.35 + 0.08 + 0.07 + 0.06        # 0.96
    expected_z = 0.10 + 0.05                              # 0.15
    assert np.allclose(T[:3, 3], [expected_x, 0.0, expected_z], atol=1e-9)


def test_fk_base_yaw():
    # Yaw must not move a purely-vertical arm off the Z axis.
    q = np.array([1.234, 0.0, 0.0, 0.0, 0.0, 0.0])
    T = forward_kinematics(q)
    assert np.allclose(T[:3, 3], [0.0, 0.0, TOTAL_HEIGHT], atol=1e-9)


def test_ik_reaches_pick_pose():
    # The exact pre-grasp target used by the pick-and-place demo.
    target = make_target(0.45, 0.0, 0.47, roll=np.pi, pitch=0.0, yaw=0.0)
    q, success = inverse_kinematics(target)
    assert success
    err = pose_error(target, forward_kinematics(q))
    assert np.linalg.norm(err[:3]) < 1e-3
    assert np.linalg.norm(err[3:]) < 1e-2


@pytest.mark.parametrize('seed', range(5))
def test_ik_round_trip_random(seed):
    rng = np.random.default_rng(seed)
    # Sample away from the limits to guarantee reachability of the pose.
    q_true = rng.uniform(0.7 * JOINT_LIMITS_LOWER, 0.7 * JOINT_LIMITS_UPPER)
    target = forward_kinematics(q_true)

    q_sol, success = inverse_kinematics(target, rng_seed=seed)
    assert success

    err = pose_error(target, forward_kinematics(q_sol))
    assert np.linalg.norm(err[:3]) < 1e-3
    assert np.linalg.norm(err[3:]) < 1e-2


def test_ik_rejects_unreachable():
    # 2 m away — far outside the 0.96 m workspace radius.
    target = make_target(2.0, 0.0, 0.5, roll=np.pi)
    _, success = inverse_kinematics(target, max_restarts=3, max_iterations=150)
    assert not success
