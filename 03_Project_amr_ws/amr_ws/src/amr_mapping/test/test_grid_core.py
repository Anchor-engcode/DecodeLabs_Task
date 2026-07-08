import math

import numpy as np

from amr_mapping.grid_core import (GridConfig, OccupancyGridMap, bresenham)


def small_map():
    return OccupancyGridMap(GridConfig(width_m=4.0, height_m=4.0,
                                       resolution=0.1,
                                       origin_x=-2.0, origin_y=-2.0))


def test_bresenham_endpoints_and_connectivity():
    cells = bresenham(0, 0, 3, 7)
    assert cells[0] == (0, 0) and cells[-1] == (3, 7)
    for a, b in zip(cells, cells[1:]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


def test_world_grid_round_trip():
    m = small_map()
    cell = m.world_to_grid(0.55, -1.25)
    x, y = m.grid_to_world(*cell)
    assert abs(x - 0.55) <= 0.1 and abs(y + 1.25) <= 0.1
    assert m.world_to_grid(99.0, 0.0) is None


def test_scan_marks_hit_occupied_and_ray_free():
    m = small_map()
    # single beam along +x, obstacle at 1.0 m
    for _ in range(6):  # several hits push log-odds past the threshold
        m.integrate_scan(pose=(0.0, 0.0, 0.0), ranges=[1.0],
                         angle_min=0.0, angle_increment=0.0,
                         range_min=0.1, range_max=3.5)
    values = m.to_occupancy_values()
    hit = m.world_to_grid(1.0, 0.0)
    mid = m.world_to_grid(0.5, 0.0)
    assert values[hit] == 100
    assert values[mid] == 0
    behind = m.world_to_grid(1.5, 0.0)
    assert values[behind] == -1  # never observed behind the wall


def test_inf_range_clears_free_space():
    m = small_map()
    for _ in range(6):
        m.integrate_scan(pose=(0.0, 0.0, 0.0), ranges=[math.inf],
                         angle_min=0.0, angle_increment=0.0,
                         range_min=0.1, range_max=3.5, max_free_range=1.5)
    values = m.to_occupancy_values()
    assert values[m.world_to_grid(1.0, 0.0)] == 0
    assert not np.any(values == 100)


def test_flat_data_layout_row_major():
    m = small_map()
    m._apply(0, 3, 5.0)  # force one occupied cell at row 0, col 3
    flat = m.to_flat_data()
    assert len(flat) == 40 * 40
    assert flat[3] == 100


def test_reset_and_observed_fraction():
    m = small_map()
    assert m.observed_fraction() == 0.0
    m.integrate_scan((0, 0, 0), [1.0], 0.0, 0.0, 0.1, 3.5)
    assert m.observed_fraction() > 0.0
    m.reset()
    assert m.observed_fraction() == 0.0
