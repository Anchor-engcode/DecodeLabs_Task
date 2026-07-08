"""Workspace-level integration test (pure Python, no ROS runtime).

Loads the shipped ground-truth maze map, inflates it by the robot radius and
verifies that the custom A* finds a path from the spawn point (-4, -4) to
the goal area (4, 4) - i.e. planning works end-to-end on the actual maze
geometry, and Manhattan expands no more nodes than Dijkstra (the deck's
benchmarking conclusion).

Run: ./scripts/run_tests.sh (sets PYTHONPATH; ROS install not required).
"""
import os

import numpy as np
import pytest

from amr_mapping.map_io import load_map
from amr_planning.astar_core import astar, find_nearest_free
from amr_planning.inflation import inflate

MAP_YAML = os.path.join(os.path.dirname(__file__), "..", "src",
                        "amr_localization", "maps", "maze.yaml")
INFLATION_M = 0.28


def _planning_grid():
    values, res, ox, oy = load_map(MAP_YAML)
    occupied = values == 100
    return inflate(occupied, int(round(INFLATION_M / res))), res, ox, oy


def _cell(x, y, res, ox, oy):
    return (int((y - oy) / res), int((x - ox) / res))


def test_maze_spawn_to_goal_is_plannable():
    occupied, res, ox, oy = _planning_grid()
    start = find_nearest_free(occupied, _cell(-4, -4, res, ox, oy), 12)
    goal = find_nearest_free(occupied, _cell(4, 4, res, ox, oy), 12)
    assert start is not None and goal is not None
    path, stats = astar(occupied, start, goal, heuristic="manhattan")
    assert stats.success, stats.failure_reason
    # sanity: straight-line distance is ~11.3 m; a maze path must be longer
    assert stats.path_cost * res > 11.0
    assert all(not occupied[r, c] for r, c in path)


def test_manhattan_beats_dijkstra_on_maze():
    occupied, res, ox, oy = _planning_grid()
    start = find_nearest_free(occupied, _cell(-4, -4, res, ox, oy), 12)
    goal = find_nearest_free(occupied, _cell(4, 4, res, ox, oy), 12)
    _, s_manhattan = astar(occupied, start, goal, heuristic="manhattan")
    _, s_dijkstra = astar(occupied, start, goal, heuristic="zero")
    assert s_manhattan.success and s_dijkstra.success
    assert s_manhattan.path_cost == pytest.approx(s_dijkstra.path_cost)
    assert s_manhattan.nodes_expanded <= s_dijkstra.nodes_expanded


def test_dynamic_obstacle_can_be_routed_around():
    """Blocking the patrol point must still leave a way to the goal."""
    occupied, res, ox, oy = _planning_grid()
    obst = _cell(3.75, 1.5, res, ox, oy)           # patrol midpoint
    blocked = occupied.copy()
    rr = int(round((0.15 + INFLATION_M) / res))    # obstacle + robot radius
    blocked = inflate(_single(blocked.shape, obst, rr), 0) | blocked
    start = find_nearest_free(blocked, _cell(-4, -4, res, ox, oy), 12)
    goal = find_nearest_free(blocked, _cell(4, 4, res, ox, oy), 12)
    path, stats = astar(blocked, start, goal, heuristic="manhattan")
    assert stats.success, "corridor must remain passable around the obstacle"


def _single(shape, cell, radius):
    g = np.zeros(shape, dtype=bool)
    g[cell] = True
    return inflate(g, radius)
