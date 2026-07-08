"""Unit tests for the A* core (run with plain pytest, no ROS needed)."""
import numpy as np
import pytest

from amr_planning.astar_core import (astar, decimate_path, euclidean,
                                     find_nearest_free, manhattan, zero)


def grid(rows):
    return np.array([[ch == '#' for ch in row] for row in rows], dtype=bool)


def test_straight_line():
    g = grid(["....", "....", "...."])
    path, stats = astar(g, (0, 0), (0, 3))
    assert stats.success
    assert path[0] == (0, 0) and path[-1] == (0, 3)
    assert stats.path_cost == pytest.approx(3.0)


def test_wall_detour():
    g = grid([".....",
              ".###.",
              ".....",])
    path, stats = astar(g, (0, 0), (2, 4))
    assert stats.success
    assert all(not g[r, c] for r, c in path)
    # 4-connected steps only
    for a, b in zip(path, path[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def test_unreachable_goal():
    g = grid([".#.",
              ".#.",
              ".#.",])
    path, stats = astar(g, (0, 0), (0, 2))
    assert not stats.success
    assert path == []
    assert "unreachable" in stats.failure_reason


def test_start_inside_obstacle_fails():
    g = grid(["#.", ".."])
    path, stats = astar(g, (0, 0), (1, 1))
    assert not stats.success and "start" in stats.failure_reason


def test_manhattan_optimality_matches_dijkstra():
    rng = np.random.default_rng(7)
    g = rng.random((40, 40)) < 0.25
    g[0, 0] = False
    g[39, 39] = False
    p_m, s_m = astar(g, (0, 0), (39, 39), heuristic="manhattan")
    p_d, s_d = astar(g, (0, 0), (39, 39), heuristic="zero")
    assert s_m.success == s_d.success
    if s_m.success:
        # both optimal -> equal cost; A* must not expand more than Dijkstra
        assert s_m.path_cost == pytest.approx(s_d.path_cost)
        assert s_m.nodes_expanded <= s_d.nodes_expanded


def test_diagonal_no_corner_cutting():
    g = grid([".#",
              "#.",])
    path, stats = astar(g, (0, 0), (1, 1), allow_diagonal=True)
    assert not stats.success  # squeezing through the corner is forbidden


def test_heuristic_values():
    assert manhattan((0, 0), (3, 4)) == 7
    assert euclidean((0, 0), (3, 4)) == pytest.approx(5.0)
    assert zero((0, 0), (3, 4)) == 0.0


def test_find_nearest_free():
    g = grid(["###",
              "#.#",
              "###",])
    assert find_nearest_free(g, (0, 0), 3) == (1, 1)
    assert find_nearest_free(g, (1, 1), 3) == (1, 1)
    g_full = grid(["##", "##"])
    assert find_nearest_free(g_full, (0, 0), 1) is None


def test_decimate_preserves_endpoints_and_corners():
    path = [(0, i) for i in range(10)] + [(r, 9) for r in range(1, 6)]
    out = decimate_path(path, keep_every=4)
    assert out[0] == path[0] and out[-1] == path[-1]
    assert (0, 9) in out  # the corner survives
