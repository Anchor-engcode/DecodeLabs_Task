"""Path follower node (pure pursuit).

Single writer on /cmd_vel (clean single-authority design: the obstacle
monitor only publishes advisory signals, never velocity commands).

Subscribes:
    /planned_path   (nav_msgs/Path)     - path to track; empty path = stop.
    /obstacle_alert (std_msgs/Bool)     - True gates linear velocity to 0.
                                          Rotation stays allowed so the robot
                                          can turn toward a re-routed path
                                          instead of deadlocking.
    /speed_scale    (std_msgs/Float32)  - [0..1] tanh deceleration factor
                                          from the obstacle monitor
                                          (PDF requirement 3).

Publishes:
    /cmd_vel               (geometry_msgs/Twist)
    /follower/goal_reached (std_msgs/Bool) - True once per completed goal.

Pose source: TF map -> base_footprint (valid in both SLAM-live and AMCL
modes).
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import Twist
from nav_msgs.msg import Path
from std_msgs.msg import Bool, Float32
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException

from amr_control.pure_pursuit import (Command, PurePursuitConfig,
                                      PurePursuitController)


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class PathFollower(Node):
    """Tracks /planned_path with pure pursuit and publishes /cmd_vel."""

    def __init__(self) -> None:
        super().__init__("path_follower")

        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("lookahead_m", 0.45)
        self.declare_parameter("v_max", 0.25)
        self.declare_parameter("w_max", 1.2)
        self.declare_parameter("k_ang", 2.0)
        self.declare_parameter("goal_tolerance_m", 0.18)
        self.declare_parameter("rotate_in_place_threshold_rad", 0.8)
        self.declare_parameter("slow_down_dist_m", 0.5)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_footprint")

        cfg = PurePursuitConfig(
            lookahead_m=float(self.get_parameter("lookahead_m").value),
            v_max=float(self.get_parameter("v_max").value),
            w_max=float(self.get_parameter("w_max").value),
            k_ang=float(self.get_parameter("k_ang").value),
            goal_tolerance_m=float(self.get_parameter("goal_tolerance_m").value),
            rotate_in_place_threshold_rad=float(
                self.get_parameter("rotate_in_place_threshold_rad").value),
            slow_down_dist_m=float(self.get_parameter("slow_down_dist_m").value),
        )
        self._controller = PurePursuitController(cfg)
        self._map_frame = str(self.get_parameter("map_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)

        self._alert = False
        self._speed_scale = 1.0
        self._goal_announced = False

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.create_subscription(Path, "planned_path", self._on_path, 10)
        self.create_subscription(Bool, "obstacle_alert", self._on_alert, 10)
        self.create_subscription(Float32, "speed_scale", self._on_scale, 10)
        self._cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self._reached_pub = self.create_publisher(
            Bool, "follower/goal_reached", 10)

        rate = float(self.get_parameter("control_rate_hz").value)
        self._timer = self.create_timer(1.0 / max(rate, 1.0), self._on_timer)
        self.get_logger().info("path follower ready (pure pursuit)")

    # ------------------------------------------------------------ inputs --
    def _on_path(self, msg: Path) -> None:
        if not msg.poses:
            if self._controller.has_path:
                self.get_logger().info("empty path received -> stopping")
            self._controller.clear_path()
            self._publish_stop()
            return
        points = [(p.pose.position.x, p.pose.position.y) for p in msg.poses]
        self._controller.set_path(points)
        self._goal_announced = False
        self.get_logger().info(f"tracking new path ({len(points)} waypoints)")

    def _on_alert(self, msg: Bool) -> None:
        if msg.data and not self._alert:
            self.get_logger().warn("obstacle alert -> linear velocity gated")
        self._alert = bool(msg.data)

    def _on_scale(self, msg: Float32) -> None:
        self._speed_scale = max(0.0, min(1.0, float(msg.data)))

    # ------------------------------------------------------------ control -
    def _robot_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            t = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, Time())
        except (LookupException, ConnectivityException,
                ExtrapolationException):
            return None
        q = t.transform.rotation
        return (t.transform.translation.x,
                t.transform.translation.y,
                yaw_from_quaternion(q.x, q.y, q.z, q.w))

    def _on_timer(self) -> None:
        if not self._controller.has_path:
            return
        pose = self._robot_pose()
        if pose is None:
            self._publish_stop()
            return

        cmd: Command = self._controller.compute(
            *pose, speed_scale=self._speed_scale)

        if cmd.goal_reached:
            self._publish_stop()
            if not self._goal_announced:
                self._goal_announced = True
                self._reached_pub.publish(Bool(data=True))
                self.get_logger().info("goal reached")
            return

        twist = Twist()
        # Safety gate: obstacle alert stops translation but leaves rotation
        # free so the robot can turn toward a detour path.
        twist.linear.x = 0.0 if self._alert else cmd.v
        twist.angular.z = cmd.w
        self._cmd_pub.publish(twist)

    def _publish_stop(self) -> None:
        self._cmd_pub.publish(Twist())


def main() -> None:
    rclpy.init()
    node = PathFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._publish_stop()
        except Exception:
            pass  # context may already be shutting down
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
