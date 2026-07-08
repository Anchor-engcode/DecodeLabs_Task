import numpy as np

from amr_planning.inflation import disk_offsets, inflate


def test_zero_radius_is_copy():
    g = np.zeros((5, 5), dtype=bool)
    g[2, 2] = True
    out = inflate(g, 0)
    assert np.array_equal(out, g)
    assert out is not g


def test_single_cell_grows_to_disk():
    g = np.zeros((9, 9), dtype=bool)
    g[4, 4] = True
    out = inflate(g, 2)
    assert out[4, 6] and out[6, 4] and out[4, 2] and out[2, 4]
    assert not out[4, 7]           # beyond the radius
    assert not out[1, 1]           # corner outside the disk
    assert out[5, 5]               # inside the disk


def test_border_clipping():
    g = np.zeros((4, 4), dtype=bool)
    g[0, 0] = True
    out = inflate(g, 3)            # must not raise / wrap around
    assert out[0, 3] and out[3, 0]


def test_disk_offsets_radius1():
    offs = set(disk_offsets(1))
    assert offs == {(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)}
