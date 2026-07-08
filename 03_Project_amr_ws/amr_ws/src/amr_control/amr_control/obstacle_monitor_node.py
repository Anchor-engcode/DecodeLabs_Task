"""Obstacle monitor node (PDF requirement 3).

Watches the front sector of /scan, computes the proximity error relative to
the stop distance and publishes:

    /obstacle_alert (std_msgs/Bool)    - True when an object sits closer than
        stop_distance directly ahead (released at stop + hysteresis).
    /speed_scale    (std_msgs/Float32) - smooth deceleration factor in [0,1]
        implementing the deck's law:

            error = clearance - stop_distance
            twist.linear.x = max_speed * tanh(gain * error)

        The follower multiplies its nominal speed by this scale, giving
        gradual, non-jerky slow-down as the robot approaches an obstacle.

This node intentionally does NOT publish /cmd_vel: the path follower is the
single command authority, which avoids two publishers fighting on the same
topic.
"""
from __future__ import annotations

import math
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32


class ObstacleMonitor(Node):
    """Front-sector proximity watchdog with tanh speed governor."""

    def __init__(self) -> None:
        super().__init__("obstacle_monitor")

        self.declare_parameter("front_sector_deg", 60.0)
        self.declare_parameter("safe_distance_m", 0.8)
        self.declare_parameter("stop_distance_m", 0.35)
        self.declare_parameter("hysteresis_m", 0.1)
        self.declare_parameter("tanh_gain", 2.5)

        self._alert = False
        self._mask_cache_len: Optional[int] = None
        self._mask_indices: list = []

        self.create_subscription(
            LaserScan, "scan", self._on_scan, qos_profile_sensor_data)
        self._alert_pub = self.create_publisher(Bool, "obstacle_alert", 10)
        self._scale_pub = self.create_publisher(Float32, "speed_scale", 10)
        self.get_logger().info("obstacle monitor ready")

    # ------------------------------------------------------------ helpers -
    def _front_indices(self, scan: LaserScan) -> list:
        """Indices whose beam angle lies within +/- sector/2 of forward."""
        n = len(scan.ranges)
        if self._mask_cache_len == n:
            return self._mask_indices
        half = math.radians(
            float(self.get_parameter("front_sector_deg").value)) / 2.0
        indices = []
        for i in range(n):
            angle = scan.angle_min + i * scan.angle_increment
            # wrap to (-pi, pi]
            while angle > math.pi:
                angle -= 2.0 * math.pi
            while angle <= -math.pi:
                angle += 2.0 * math.pi
            if -half <= angle <= half:
                indices.append(i)
        self._mask_cache_len = n
        self._mask_indices = indices
        return indices

    # ------------------------------------------------------------ update --
    def _on_scan(self, scan: LaserScan) -> None:
        stop_d = float(self.get_parameter("stop_distance_m").value)
        safe_d = float(self.get_parameter("safe_distance_m").value)
        hyst = float(self.get_parameter("hysteresis_m").value)
        gain = float(self.get_parameter("tanh_gain").value)

        clearance = math.inf
        for i in self._front_indices(scan):
            rng = scan.ranges[i]
            if math.isfinite(rng) and scan.range_min <= rng <= scan.range_max:
                clearance = min(clearance, rng)

        # --- alert with hysteresis (prevents chattering at the boundary) ---
        if not self._alert and clearance < stop_d:
            self._alert = True
            self.get_logger().warn(
                f"OBSTACLE at {clearance:.2f} m (< {stop_d:.2f} m) -> STOP")
        elif self._alert and clearance > stop_d + hyst:
            self._alert = False
            self.get_logger().info(
                f"path clear ({clearance:.2f} m) -> alert released")

        # --- smooth tanh deceleration (deck: v = v_max * tanh(error)) ------
        if clearance >= safe_d:
            scale = 1.0
        else:
            error = clearance - stop_d          # proximity error
            scale = max(0.0, math.tanh(gain * error))

        self._alert_pub.publish(Bool(data=self._alert))
        self._scale_pub.publish(Float32(data=float(min(1.0, scale))))


def main() -> None:
    rclpy.init()
    node = ObstacleMonitor()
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
