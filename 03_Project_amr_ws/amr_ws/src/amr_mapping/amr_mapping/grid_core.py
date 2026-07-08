"""Log-odds occupancy grid mapping core.

Pure-Python/NumPy implementation with zero ROS dependencies so it can be
unit-tested in isolation. The ROS node (`occupancy_grid_mapper.py`) is a thin
wrapper around this module.

Cell semantics (matching the PDF's grid slide):
    -1  : unknown territory (never observed)
     0  : verified free space
    100 : verified obstacle (wall / barrier)

Update rule (standard binary Bayes filter in log-odds form):
    l(cell) += l_occ   if the beam endpoint hits the cell
    l(cell) += l_free  for every cell the beam traverses
    l is clamped to [l_min, l_max] to keep the map responsive to change.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

Cell = Tuple[int, int]  # (row, col)


@dataclass(frozen=True)
class GridConfig:
    """Geometry of the occupancy grid."""

    width_m: float = 12.0
    height_m: float = 12.0
    resolution: float = 0.05
    origin_x: float = -6.0
    origin_y: float = -6.0

    @property
    def width_cells(self) -> int:
        return int(round(self.width_m / self.resolution))

    @property
    def height_cells(self) -> int:
        return int(round(self.height_m / self.resolution))


def bresenham(r0: int, c0: int, r1: int, c1: int) -> List[Cell]:
    """Integer Bresenham line from (r0, c0) to (r1, c1), both inclusive."""
    cells: List[Cell] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r1 >= r0 else -1
    sc = 1 if c1 >= c0 else -1
    err = dc - dr
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dr:
            err -= dr
            c += sc
        if e2 < dc:
            err += dc
            r += sr
    return cells


class OccupancyGridMap:
    """Occupancy grid built incrementally from 2D LiDAR scans."""

    def __init__(
        self,
        config: GridConfig,
        l_occ: float = 0.9,
        l_free: float = -0.35,
        l_min: float = -4.0,
        l_max: float = 4.0,
        occ_prob_threshold: float = 0.60,
        free_prob_threshold: float = 0.40,
    ) -> None:
        self.config = config
        self._l_occ = l_occ
        self._l_free = l_free
        self._l_min = l_min
        self._l_max = l_max
        self._occ_thresh = occ_prob_threshold
        self._free_thresh = free_prob_threshold
        shape = (config.height_cells, config.width_cells)
        self._log_odds = np.zeros(shape, dtype=np.float32)
        self._observed = np.zeros(shape, dtype=bool)

    # ------------------------------------------------------------ frames --
    def world_to_grid(self, x: float, y: float) -> Optional[Cell]:
        """Continuous world (x, y) -> discrete [row, col]; None if outside."""
        c = int(math.floor((x - self.config.origin_x) / self.config.resolution))
        r = int(math.floor((y - self.config.origin_y) / self.config.resolution))
        if 0 <= r < self.config.height_cells and 0 <= c < self.config.width_cells:
            return (r, c)
        return None

    def grid_to_world(self, r: int, c: int) -> Tuple[float, float]:
        """Cell center of [row, col] in world coordinates."""
        x = self.config.origin_x + (c + 0.5) * self.config.resolution
        y = self.config.origin_y + (r + 0.5) * self.config.resolution
        return (x, y)

    # ------------------------------------------------------------ update --
    def integrate_scan(
        self,
        pose: Tuple[float, float, float],
        ranges: Sequence[float],
        angle_min: float,
        angle_increment: float,
        range_min: float,
        range_max: float,
        max_free_range: float = 6.0,
        beam_step: int = 1,
    ) -> None:
        """Fuse one LaserScan taken from ``pose`` = (x, y, yaw) in map frame."""
        origin = self.world_to_grid(pose[0], pose[1])
        if origin is None:
            return
        r0, c0 = origin
        x, y, yaw = pose
        for i in range(0, len(ranges), max(1, beam_step)):
            rng = ranges[i]
            hit = True
            if rng is None or not math.isfinite(rng):
                rng = min(max_free_range, range_max)
                hit = False
            elif rng < range_min:
                continue  # spurious self-hit; no information
            elif rng >= range_max:
                rng = min(max_free_range, range_max)
                hit = False
            elif rng > max_free_range:
                rng = max_free_range
                hit = False
            angle = yaw + angle_min + i * angle_increment
            ex = x + rng * math.cos(angle)
            ey = y + rng * math.sin(angle)
            end = self.world_to_grid(ex, ey)
            if end is None:
                # Clip the beam to the grid border by shortening it.
                end = self._clip_endpoint(x, y, ex, ey)
                hit = False
                if end is None:
                    continue
            ray = bresenham(r0, c0, end[0], end[1])
            free_cells = ray[:-1] if hit else ray
            for (rr, cc) in free_cells:
                self._apply(rr, cc, self._l_free)
            if hit:
                rr, cc = ray[-1]
                self._apply(rr, cc, self._l_occ)

    def _apply(self, r: int, c: int, delta: float) -> None:
        v = self._log_odds[r, c] + delta
        self._log_odds[r, c] = min(self._l_max, max(self._l_min, v))
        self._observed[r, c] = True

    def _clip_endpoint(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> Optional[Cell]:
        """Binary-shorten a beam whose endpoint left the grid."""
        lo, hi = 0.0, 1.0
        best: Optional[Cell] = None
        for _ in range(20):
            mid = (lo + hi) / 2.0
            cell = self.world_to_grid(x0 + (x1 - x0) * mid, y0 + (y1 - y0) * mid)
            if cell is None:
                hi = mid
            else:
                best = cell
                lo = mid
        return best

    # ------------------------------------------------------------ export --
    def probabilities(self) -> np.ndarray:
        """Occupancy probability per cell, p = 1 - 1/(1 + e^l)."""
        return 1.0 - 1.0 / (1.0 + np.exp(self._log_odds))

    def to_occupancy_values(self) -> np.ndarray:
        """Trinary int8 grid: -1 unknown / 0 free / 100 occupied."""
        p = self.probabilities()
        out = np.full(p.shape, -1, dtype=np.int8)
        occ = self._observed & (p > self._occ_thresh)
        free = self._observed & (p < self._free_thresh)
        out[occ] = 100
        out[free] = 0
        return out

    def to_flat_data(self) -> List[int]:
        """Row-major flat list (row 0 = min y), as nav_msgs/OccupancyGrid."""
        return self.to_occupancy_values().flatten(order="C").tolist()

    def observed_fraction(self) -> float:
        """Fraction of cells observed at least once (mapping progress)."""
        return float(np.count_nonzero(self._observed)) / self._observed.size

    def reset(self) -> None:
        """Clear the map back to fully unknown."""
        self._log_odds.fill(0.0)
        self._observed.fill(False)


def occupancy_values_iterable_to_array(
    data: Iterable[int], height: int, width: int
) -> np.ndarray:
    """Reshape a flat OccupancyGrid data field into an (H, W) int16 array."""
    arr = np.asarray(list(data), dtype=np.int16)
    return arr.reshape((height, width))
