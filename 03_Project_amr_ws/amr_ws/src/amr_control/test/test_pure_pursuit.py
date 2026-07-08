import math

from amr_control.pure_pursuit import (PurePursuitConfig,
                                      PurePursuitController, wrap_angle)


def controller():
    return PurePursuitController(PurePursuitConfig(
        lookahead_m=0.4, v_max=0.3, w_max=1.0, goal_tolerance_m=0.15))


def test_wrap_angle():
    assert wrap_angle(3 * math.pi) == math.pi
    assert abs(wrap_angle(-3 * math.pi) - math.pi) < 1e-9
    assert wrap_angle(0.3) == 0.3


def test_no_path_gives_zero():
    cmd = controller().compute(0, 0, 0)
    assert cmd.v == 0 and cmd.w == 0 and not cmd.goal_reached


def test_straight_ahead_drives_forward():
    c = controller()
    c.set_path([(0.5, 0.0), (1.0, 0.0), (2.0, 0.0)])
    cmd = c.compute(0.0, 0.0, 0.0)
    assert cmd.v > 0.0
    assert abs(cmd.w) < 0.2


def test_target_left_turns_left():
    c = controller()
    c.set_path([(0.0, 1.0), (0.0, 2.0)])
    cmd = c.compute(0.0, 0.0, 0.0)  # facing +x, path is at +y (left)
    assert cmd.w > 0.0
    assert cmd.v == 0.0  # 90 deg error -> rotate in place


def test_goal_reached_and_speed_scale():
    c = controller()
    c.set_path([(1.0, 0.0)])
    cmd = c.compute(0.95, 0.0, 0.0)
    assert cmd.goal_reached and not c.has_path

    c.set_path([(0.5, 0.0), (3.0, 0.0)])
    full = c.compute(0.0, 0.0, 0.0, speed_scale=1.0).v
    half = c.compute(0.0, 0.0, 0.0, speed_scale=0.5).v
    stopped = c.compute(0.0, 0.0, 0.0, speed_scale=0.0).v
    assert full > half > stopped == 0.0
