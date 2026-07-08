"""Obstacle inflation ("The Margin Constraint" from the PDF).

A path that touches a wall cell is mathematically valid but physically
results in the robot scraping its chassis. Inflating every obstacle by the
robot radius turns the point-robot planning problem back into a physically
safe one: A* then plans for the robot's true footprint.

Pure NumPy; no ROS imports.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def disk_offsets(radius_cells: int) -> List[Tuple[int, int]]:
    """All (dr, dc) integer offsets within a disk of ``radius_cells``."""
    offsets: List[Tuple[int, int]] = []
    r2 = radius_cells * radius_cells
    for dr in range(-radius_cells, radius_cells + 1):
        for dc in range(-radius_cells, radius_cells + 1):
            if dr * dr + dc * dc <= r2:
                offsets.append((dr, dc))
    return offsets


def inflate(occupied: np.ndarray, radius_cells: int) -> np.ndarray:
    """Binary-dilate the obstacle mask by a disk structuring element.

    Args:
        occupied: bool (H, W) obstacle mask.
        radius_cells: inflation radius in cells (0 -> returns a copy).

    Returns:
        New bool array with every obstacle grown by ``radius_cells``.
    """
    if radius_cells <= 0:
        return occupied.copy()
    h, w = occupied.shape
    out = occupied.copy()
    rows, cols = np.nonzero(occupied)
    if rows.size == 0:
        return out
    for dr, dc in disk_offsets(radius_cells):
        if dr == 0 and dc == 0:
            continue
        nr = rows + dr
        nc = cols + dc
        valid = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
        out[nr[valid], nc[valid]] = True
    return out
