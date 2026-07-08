"""A* global planner node (PDF requirement 2).

Subscribes:
    /map  (nav_msgs/OccupancyGrid, transient-local) - static or live map.
    /scan (sensor_msgs/LaserScan) - recent obstacle endpoints are overlaid
          onto the planning grid ("local costmap awareness"), so re-routing
          works even when the underlying map is static (AMCL mode) and a
          dynamic obstacle appears that the map has never seen.

Serves:
    /plan_path (nav_msgs/srv/GetPlan) - plan from start to goal pose.

Publishes:
    /planned_path (nav_msgs/Path) - latest plan, consumed by the follower
    and visualized in RViz.

Pipeline per request: threshold map -> overlay live scan cells -> inflate by
robot radius -> snap start/goal to nearest free cell -> A* (Manhattan by
default) -> decimate -> stamp orientations -> publish + return.
"""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import (QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy,
                       qos_profile_sensor_data)

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from nav_msgs.srv import GetPlan
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException

from amr_planning.astar_core import (astar, decimate_path, find_nearest_free)
from amr_planning.inflation import inflate

Cell = Tuple[int, int]


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quaternion_from_yaw(yaw: float) -> Tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


class AStarPlanner(Node):
    """Global planner exposing a GetPlan service backed by custom A*."""

    def __init__(self) -> None:
        super().__init__("astar_planner")

        self.declare_parameter("heuristic", "manhattan")
        self.declare_parameter("allow_diagonal", False)
        self.declare_parameter("inflation_radius_m", 0.28)
        self.declare_parameter("occupied_threshold", 50)
        self.declare_parameter("unknown_is_obstacle", False)
        self.declare_parameter("nearest_free_search_m", 0.45)
        self.declare_parameter("path_decimation", 3)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("lidar_frame", "lidar_link")
        self.declare_parameter("scan_obstacle_persist_s", 8.0)
        self.declare_parameter("scan_obstacle_max_range_m", 3.0)

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._lidar_frame = str(self.get_parameter("lidar_frame").value)

        self._map_msg: Optional[OccupancyGrid] = None
        # live obstacle overlay: cell -> last-seen wall time
        self._scan_cells: Dict[Cell, float] = {}

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(OccupancyGrid, "map", self._on_map, map_qos)
        self.create_subscription(LaserScan, "scan", self._on_scan,
                                 qos_profile_sensor_data)
        self._path_pub = self.create_publisher(Path, "planned_path", 10)
        self._srv = self.create_service(GetPlan, "plan_path", self._on_plan)
        self.get_logger().info(
            "A* planner ready (heuristic="
            f"{self.get_parameter('heuristic').value}, service /plan_path)")

    # ------------------------------------------------------------ inputs --
    def _on_map(self, msg: OccupancyGrid) -> None:
        first = self._map_msg is None
        self._map_msg = msg
        if first:
            self.get_logger().info(
                f"map received: {msg.info.width}x{msg.info.height} @ "
                f"{msg.info.resolution:.2f} m")

    def _on_scan(self, scan: LaserScan) -> None:
        """Record obstacle endpoints (in map frame) for the live overlay."""
        if self._map_msg is None:
            return
        try:
            t = self._tf_buffer.lookup_transform(
                self._map_frame, self._lidar_frame, Time())
        except (LookupException, ConnectivityException,
                ExtrapolationException):
            return
        q = t.transform.rotation
        lx = t.transform.translation.x
        ly = t.transform.translation.y
        lyaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)

        max_range = float(self.get_parameter("scan_obstacle_max_range_m").value)
        now = time.monotonic()
        info = self._map_msg.info
        for i in range(0, len(scan.ranges), 2):
            rng = scan.ranges[i]
            if not math.isfinite(rng):
                continue
            if rng < scan.range_min or rng > min(max_range, scan.range_max):
                continue
            angle = lyaw + scan.angle_min + i * scan.angle_increment
            ex = lx + rng * math.cos(angle)
            ey = ly + rng * math.sin(angle)
            c = int((ex - info.origin.position.x) / info.resolution)
            r = int((ey - info.origin.position.y) / info.resolution)
            if 0 <= r < info.height and 0 <= c < info.width:
                self._scan_cells[(r, c)] = now
        # prune expired cells
        persist = float(self.get_parameter("scan_obstacle_persist_s").value)
        expired = [cell for cell, ts in self._scan_cells.items()
                   if now - ts > persist]
        for cell in expired:
            del self._scan_cells[cell]

    # ------------------------------------------------------------ service -
    def _on_plan(self, request: GetPlan.Request,
                 response: GetPlan.Response) -> GetPlan.Response:
        response.plan = Path()
        response.plan.header.frame_id = self._map_frame
        response.plan.header.stamp = self.get_clock().now().to_msg()

        if self._map_msg is None:
            self.get_logger().error("plan request but no map received yet")
            return response

        occupied, info = self._build_planning_grid()
        res = info.resolution
        ox, oy = info.origin.position.x, info.origin.position.y

        def to_cell(p: PoseStamped) -> Cell:
            return (int((p.pose.position.y - oy) / res),
                    int((p.pose.position.x - ox) / res))

        search_cells = max(
            1, int(float(self.get_parameter("nearest_free_search_m").value) / res))
        start = find_nearest_free(occupied, to_cell(request.start), search_cells)
        goal = find_nearest_free(occupied, to_cell(request.goal), search_cells)
        if start is None or goal is None:
            self.get_logger().error(
                "start or goal has no free cell nearby (inside obstacle?)")
            return response

        heuristic = str(self.get_parameter("heuristic").value)
        allow_diag = bool(self.get_parameter("allow_diagonal").value)
        cells, stats = astar(occupied, start, goal, heuristic, allow_diag)
        self.get_logger().info(stats.summary())
        if not stats.success:
            return response

        keep = int(self.get_parameter("path_decimation").value)
        cells = decimate_path(cells, keep)
        response.plan.poses = self._cells_to_poses(cells, res, ox, oy)
        self._path_pub.publish(response.plan)
        return response

    # ------------------------------------------------------------ helpers -
    def _build_planning_grid(self):
        """Map + live scan overlay + inflation -> boolean obstacle grid."""
        msg = self._map_msg
        info = msg.info
        values = np.asarray(msg.data, dtype=np.int16).reshape(
            (info.height, info.width))
        occ_thresh = int(self.get_parameter("occupied_threshold").value)
        occupied = values >= occ_thresh
        if bool(self.get_parameter("unknown_is_obstacle").value):
            occupied |= values < 0

        for (r, c) in self._scan_cells:
            if 0 <= r < info.height and 0 <= c < info.width:
                occupied[r, c] = True

        radius_cells = int(round(
            float(self.get_parameter("inflation_radius_m").value)
            / info.resolution))
        return inflate(occupied, radius_cells), info

    def _cells_to_poses(self, cells, res, ox, oy):
        poses = []
        stamp = self.get_clock().now().to_msg()
        for i, (r, c) in enumerate(cells):
            p = PoseStamped()
            p.header.frame_id = self._map_frame
            p.header.stamp = stamp
            p.pose.position.x = ox + (c + 0.5) * res
            p.pose.position.y = oy + (r + 0.5) * res
            if i + 1 < len(cells):
                nr, nc = cells[i + 1]
                yaw = math.atan2((nr - r), (nc - c))
            elif len(cells) >= 2:
                pr, pc = cells[i - 1]
                yaw = math.atan2((r - pr), (c - pc))
            else:
                yaw = 0.0
            qx, qy, qz, qw = quaternion_from_yaw(yaw)
            p.pose.orientation.x = qx
            p.pose.orientation.y = qy
            p.pose.orientation.z = qz
            p.pose.orientation.w = qw
            poses.append(p)
        return poses


def main() -> None:
    rclpy.init()
    node = AStarPlanner()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
