"""Pure-pursuit path tracking controller (pure Python, no ROS).

Given the robot pose and a polyline path in the same frame, computes
(linear, angular) velocity commands that chase a lookahead point on the
path. Large heading errors trigger rotate-in-place so the differential
drive never carves wide blind arcs in narrow maze corridors.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


def wrap_angle(a: float) -> float:
    """Wrap to (-pi, pi]."""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a


@dataclass
class PurePursuitConfig:
    lookahead_m: float = 0.45
    v_max: float = 0.25
    w_max: float = 1.2
    k_ang: float = 2.0
    goal_tolerance_m: float = 0.18
    rotate_in_place_threshold_rad: float = 0.8
    slow_down_dist_m: float = 0.5
    search_window: int = 30  # path points scanned ahead of last progress


@dataclass
class Command:
    v: float = 0.0
    w: float = 0.0
    goal_reached: bool = False


class PurePursuitController:
    """Stateful tracker: remembers progress along the current path."""

    def __init__(self, config: Optional[PurePursuitConfig] = None) -> None:
        self.config = config or PurePursuitConfig()
        self._path: List[Tuple[float, float]] = []
        self._progress_idx = 0

    # ------------------------------------------------------------ path ----
    def set_path(self, points: Sequence[Tuple[float, float]]) -> None:
        """Install a new path (list of (x, y)); resets progress."""
        self._path = [(float(p[0]), float(p[1])) for p in points]
        self._progress_idx = 0

    def clear_path(self) -> None:
        self._path = []
        self._progress_idx = 0

    @property
    def has_path(self) -> bool:
        return len(self._path) >= 1

    # ------------------------------------------------------------ control -
    def compute(self, x: float, y: float, yaw: float,
                speed_scale: float = 1.0) -> Command:
        """One control step. ``speed_scale`` in [0, 1] gates linear speed
        (fed by the obstacle monitor's tanh deceleration law)."""
        cfg = self.config
        if not self.has_path:
            return Command()

        gx, gy = self._path[-1]
        dist_goal = math.hypot(gx - x, gy - y)
        if dist_goal <= cfg.goal_tolerance_m:
            self.clear_path()
            return Command(goal_reached=True)

        self._advance_progress(x, y)
        tx, ty = self._lookahead_target(x, y)
        alpha = wrap_angle(math.atan2(ty - y, tx - x) - yaw)

        w = max(-cfg.w_max, min(cfg.w_max, cfg.k_ang * alpha))
        if abs(alpha) > cfg.rotate_in_place_threshold_rad:
            return Command(v=0.0, w=w)

        scale = max(0.0, min(1.0, speed_scale))
        v = cfg.v_max * scale
        v *= min(1.0, dist_goal / max(cfg.slow_down_dist_m, 1e-6))
        v *= max(0.2, 1.0 - abs(alpha) / cfg.rotate_in_place_threshold_rad * 0.5)
        return Command(v=v, w=w)

    # ------------------------------------------------------------ helpers -
    def _advance_progress(self, x: float, y: float) -> None:
        best_i = self._progress_idx
        best_d = math.inf
        end = min(len(self._path), self._progress_idx + self.config.search_window)
        for i in range(self._progress_idx, end):
            px, py = self._path[i]
            d = math.hypot(px - x, py - y)
            if d < best_d:
                best_d = d
                best_i = i
        self._progress_idx = best_i

    def _lookahead_target(self, x: float, y: float) -> Tuple[float, float]:
        for i in range(self._progress_idx, len(self._path)):
            px, py = self._path[i]
            if math.hypot(px - x, py - y) >= self.config.lookahead_m:
                return (px, py)
        return self._path[-1]
