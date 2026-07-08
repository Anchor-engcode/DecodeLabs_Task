"""A* (A-Star) grid search with pluggable heuristics.

Implements the exact loop from the PDF ("Implementing A*: The Priority Queue
Logic"):
    1. Initialize : push the start node into the Open List (priority queue).
    2. Evaluate   : pop node n with minimum f(n); place it in the Closed List.
    3. Check goal : if n is the goal, reconstruct the optimal path.
    4. Expand     : for each valid free neighbor, g' = g(n) + movement_cost,
                    f' = g' + h(neighbor); push to the Open List.

f(n) = g(n) + h(n):
    g(n) : exact accumulated cost from start (The Cost to Reach)
    h(n) : optimistic estimate to the goal   (The Heuristic)

Heuristics:
    manhattan : |dx| + |dy| - admissible & consistent on a 4-connected grid
                (the deck's mandated default: "strictly utilizing the
                Manhattan distance heuristic").
    euclidean : sqrt(dx^2 + dy^2) - admissible on 4- and 8-connected grids
                but weaker (underestimates more) on a 4-way grid.
    zero      : h == 0 -> the search degenerates to Dijkstra's algorithm
                ("uniform circular expansion, blind to the goal").

Pure Python/NumPy; no ROS imports. Wrapped by planner_node.py.
"""
from __future__ import annotations

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]  # (row, col)
Heuristic = Callable[[Cell, Cell], float]

SQRT2 = math.sqrt(2.0)


def manhattan(a: Cell, b: Cell) -> float:
    """Sum of absolute row/col differences (4-way grid metric)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def euclidean(a: Cell, b: Cell) -> float:
    """Straight-line distance in cells."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def zero(a: Cell, b: Cell) -> float:  # noqa: ARG001 - signature parity
    """h == 0 everywhere: A* becomes Dijkstra."""
    return 0.0


HEURISTICS: Dict[str, Heuristic] = {
    "manhattan": manhattan,
    "euclidean": euclidean,
    "zero": zero,
    "dijkstra": zero,
}


@dataclass
class PlanStats:
    """Diagnostics for benchmarking heuristics (per the deck's conclusion)."""

    success: bool = False
    nodes_expanded: int = 0
    planning_time_s: float = 0.0
    path_cost: float = 0.0
    path_cells: int = 0
    failure_reason: str = ""
    heuristic: str = ""

    def summary(self) -> str:
        if not self.success:
            return (f"A*({self.heuristic}) FAILED: {self.failure_reason} "
                    f"[expanded={self.nodes_expanded}, "
                    f"t={self.planning_time_s * 1000:.1f}ms]")
        return (f"A*({self.heuristic}) ok: cost={self.path_cost:.1f} "
                f"cells={self.path_cells} expanded={self.nodes_expanded} "
                f"t={self.planning_time_s * 1000:.1f}ms")


@dataclass
class _SearchProblem:
    occupied: np.ndarray            # bool (H, W); True = impassable
    allow_diagonal: bool = False
    _moves4: List[Tuple[int, int, float]] = field(default_factory=lambda: [
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0)])
    _moves_diag: List[Tuple[int, int, float]] = field(default_factory=lambda: [
        (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)])

    def neighbors(self, cell: Cell):
        h, w = self.occupied.shape
        r, c = cell
        for dr, dc, cost in self._moves4:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not self.occupied[nr, nc]:
                yield (nr, nc), cost
        if self.allow_diagonal:
            for dr, dc, cost in self._moves_diag:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < h and 0 <= nc < w):
                    continue
                if self.occupied[nr, nc]:
                    continue
                # Prevent corner cutting: both orthogonal cells must be free.
                if self.occupied[r + dr, c] or self.occupied[r, c + dc]:
                    continue
                yield (nr, nc), cost


def astar(
    occupied: np.ndarray,
    start: Cell,
    goal: Cell,
    heuristic: str = "manhattan",
    allow_diagonal: bool = False,
) -> Tuple[List[Cell], PlanStats]:
    """Shortest path on a boolean obstacle grid.

    Args:
        occupied: bool array (H, W); True cells are impassable.
        start, goal: (row, col) cells.
        heuristic: 'manhattan' | 'euclidean' | 'zero'/'dijkstra'.
        allow_diagonal: enable 8-connected moves (cost sqrt(2)).

    Returns:
        (path, stats). ``path`` is a start->goal inclusive list of cells,
        empty on failure; ``stats`` carries benchmark counters.
    """
    stats = PlanStats(heuristic=heuristic)
    t0 = time.perf_counter()

    h_fn = HEURISTICS.get(heuristic.lower())
    if h_fn is None:
        stats.failure_reason = f"unknown heuristic '{heuristic}'"
        stats.planning_time_s = time.perf_counter() - t0
        return [], stats

    hgt, wid = occupied.shape
    for name, cell in (("start", start), ("goal", goal)):
        if not (0 <= cell[0] < hgt and 0 <= cell[1] < wid):
            stats.failure_reason = f"{name} {cell} outside grid"
            stats.planning_time_s = time.perf_counter() - t0
            return [], stats
        if occupied[cell[0], cell[1]]:
            stats.failure_reason = f"{name} {cell} inside an obstacle"
            stats.planning_time_s = time.perf_counter() - t0
            return [], stats

    problem = _SearchProblem(occupied, allow_diagonal)
    open_heap: List[Tuple[float, int, Cell]] = []
    tie = 0
    g: Dict[Cell, float] = {start: 0.0}
    came_from: Dict[Cell, Cell] = {}
    closed: set = set()

    heapq.heappush(open_heap, (h_fn(start, goal), tie, start))
    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        closed.add(current)
        stats.nodes_expanded += 1

        if current == goal:
            path = _reconstruct(came_from, current)
            stats.success = True
            stats.path_cost = g[current]
            stats.path_cells = len(path)
            stats.planning_time_s = time.perf_counter() - t0
            return path, stats

        g_cur = g[current]
        for neighbor, move_cost in problem.neighbors(current):
            if neighbor in closed:
                continue
            tentative = g_cur + move_cost
            if tentative < g.get(neighbor, math.inf):
                g[neighbor] = tentative
                came_from[neighbor] = current
                tie += 1
                heapq.heappush(
                    open_heap, (tentative + h_fn(neighbor, goal), tie, neighbor))

    stats.failure_reason = "goal unreachable (no free path exists)"
    stats.planning_time_s = time.perf_counter() - t0
    return [], stats


def _reconstruct(came_from: Dict[Cell, Cell], node: Cell) -> List[Cell]:
    path = [node]
    while node in came_from:
        node = came_from[node]
        path.append(node)
    path.reverse()
    return path


def find_nearest_free(
    occupied: np.ndarray, cell: Cell, max_radius_cells: int
) -> Optional[Cell]:
    """BFS outward from ``cell`` to the nearest free cell (inclusive).

    Used when the robot's own footprint sits inside the inflation layer, or
    when a goal click lands marginally inside an inflated wall.
    """
    hgt, wid = occupied.shape
    r0 = min(max(cell[0], 0), hgt - 1)
    c0 = min(max(cell[1], 0), wid - 1)
    if not occupied[r0, c0]:
        return (r0, c0)
    seen = {(r0, c0)}
    queue: deque = deque([((r0, c0), 0)])
    while queue:
        (r, c), d = queue.popleft()
        if d > max_radius_cells:
            continue
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < hgt and 0 <= nc < wid):
                continue
            if (nr, nc) in seen:
                continue
            if not occupied[nr, nc]:
                return (nr, nc)
            seen.add((nr, nc))
            queue.append(((nr, nc), d + 1))
    return None


def decimate_path(path: List[Cell], keep_every: int = 3) -> List[Cell]:
    """Thin a dense cell path, always preserving endpoints and corners."""
    if len(path) <= 2 or keep_every <= 1:
        return list(path)
    out: List[Cell] = [path[0]]
    for i in range(1, len(path) - 1):
        prev_d = (path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
        next_d = (path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        if prev_d != next_d or i % keep_every == 0:
            out.append(path[i])
    out.append(path[-1])
    return out
