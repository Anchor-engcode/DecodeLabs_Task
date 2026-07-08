"""Occupancy-grid mapping node (PDF requirement 1).

Subscribes to /scan, looks up the LiDAR pose in the map frame via TF, and
integrates every beam into a log-odds occupancy grid (grid_core). Publishes
nav_msgs/OccupancyGrid on /map (transient-local so late RViz instances get
the latest map) and offers /save_map (std_srvs/Trigger) to write the
standard PGM+YAML pair.

TF assumption while mapping: map -> odom is identity (published as a static
transform by the mapping/navigation launch); odom -> base_footprint comes
from the robot_localization EKF.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import (QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy,
                       qos_profile_sensor_data)

from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException

from amr_mapping.grid_core import GridConfig, OccupancyGridMap
from amr_mapping.map_io import save_map


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw from a quaternion (2D robots only need yaw)."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class OccupancyGridMapper(Node):
    """Builds a 2D occupancy grid from simulated LiDAR (LaserScan) data."""

    def __init__(self) -> None:
        super().__init__("occupancy_grid_mapper")

        self.declare_parameter("map_frame", "map")
        self.declare_parameter("lidar_frame", "lidar_link")
        self.declare_parameter("resolution", 0.05)
        self.declare_parameter("width_m", 12.0)
        self.declare_parameter("height_m", 12.0)
        self.declare_parameter("origin_x", -6.0)
        self.declare_parameter("origin_y", -6.0)
        self.declare_parameter("publish_period_s", 0.5)
        self.declare_parameter("update_period_s", 0.2)
        self.declare_parameter("beam_step", 2)
        self.declare_parameter("max_free_range", 6.0)
        self.declare_parameter("save_directory", "~/amr_maps")
        self.declare_parameter("map_name", "maze")

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._lidar_frame = str(self.get_parameter("lidar_frame").value)
        self._beam_step = int(self.get_parameter("beam_step").value)
        self._max_free_range = float(self.get_parameter("max_free_range").value)
        self._update_period = float(self.get_parameter("update_period_s").value)

        cfg = GridConfig(
            width_m=float(self.get_parameter("width_m").value),
            height_m=float(self.get_parameter("height_m").value),
            resolution=float(self.get_parameter("resolution").value),
            origin_x=float(self.get_parameter("origin_x").value),
            origin_y=float(self.get_parameter("origin_y").value),
        )
        self._grid = OccupancyGridMap(cfg)
        self._last_update_stamp: Optional[float] = None

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        map_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )
        self._map_pub = self.create_publisher(OccupancyGrid, "map", map_qos)
        self._scan_sub = self.create_subscription(
            LaserScan, "scan", self._on_scan, qos_profile_sensor_data)
        self._save_srv = self.create_service(
            Trigger, "save_map", self._on_save_map)

        publish_period = float(self.get_parameter("publish_period_s").value)
        self._pub_timer = self.create_timer(publish_period, self._publish_map)
        self._warned_tf = False
        self.get_logger().info(
            f"mapper ready: {cfg.width_cells}x{cfg.height_cells} cells @ "
            f"{cfg.resolution} m, frame '{self._map_frame}'")

    # ------------------------------------------------------------ inputs --
    def _lookup_lidar_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            t = self._tf_buffer.lookup_transform(
                self._map_frame, self._lidar_frame, Time())
        except (LookupException, ConnectivityException,
                ExtrapolationException) as exc:
            if not self._warned_tf:
                self.get_logger().warn(
                    f"TF {self._map_frame}->{self._lidar_frame} unavailable "
                    f"yet ({exc}); waiting...")
                self._warned_tf = True
            return None
        self._warned_tf = False
        q = t.transform.rotation
        return (t.transform.translation.x,
                t.transform.translation.y,
                yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def _on_scan(self, scan: LaserScan) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if (self._last_update_stamp is not None
                and now - self._last_update_stamp < self._update_period):
            return
        pose = self._lookup_lidar_pose()
        if pose is None:
            return
        self._last_update_stamp = now
        try:
            self._grid.integrate_scan(
                pose=pose,
                ranges=scan.ranges,
                angle_min=scan.angle_min,
                angle_increment=scan.angle_increment,
                range_min=scan.range_min,
                range_max=scan.range_max,
                max_free_range=self._max_free_range,
                beam_step=self._beam_step,
            )
        except Exception as exc:  # never let one bad scan kill mapping
            self.get_logger().error(f"scan integration failed: {exc}")

    # ------------------------------------------------------------ outputs -
    def _publish_map(self) -> None:
        cfg = self._grid.config
        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._map_frame
        msg.info.resolution = cfg.resolution
        msg.info.width = cfg.width_cells
        msg.info.height = cfg.height_cells
        msg.info.origin.position.x = cfg.origin_x
        msg.info.origin.position.y = cfg.origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = self._grid.to_flat_data()
        self._map_pub.publish(msg)

    def _on_save_map(self, _request: Trigger.Request,
                     response: Trigger.Response) -> Trigger.Response:
        directory = str(self.get_parameter("save_directory").value)
        name = str(self.get_parameter("map_name").value)
        try:
            cfg = self._grid.config
            pgm, yml = save_map(
                self._grid.to_occupancy_values(), cfg.resolution,
                cfg.origin_x, cfg.origin_y, directory, name)
            coverage = self._grid.observed_fraction() * 100.0
            response.success = True
            response.message = (f"saved {pgm} and {yml} "
                                f"(coverage {coverage:.1f}%)")
            self.get_logger().info(response.message)
        except OSError as exc:
            response.success = False
            response.message = f"map save failed: {exc}"
            self.get_logger().error(response.message)
        return response


def main() -> None:
    rclpy.init()
    node = OccupancyGridMapper()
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
