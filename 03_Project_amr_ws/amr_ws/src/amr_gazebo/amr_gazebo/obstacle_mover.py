"""Dynamic obstacle mover.

Patrols the ``dynamic_obstacle`` model back and forth between two points by
calling /gazebo/set_entity_state (provided by the libgazebo_ros_state.so
world plugin loaded in maze.world). The obstacle model is static, so physics
never fights the scripted pose; the robot's LiDAR still sees it, which is
what exercises the stop / re-route logic.

Position law: sinusoidal interpolation with period ``period_s`` (smooth,
zero velocity at the turn-around points).
"""
from __future__ import annotations

import math

import rclpy
from rclpy.node import Node

from gazebo_msgs.srv import SetEntityState


class ObstacleMover(Node):
    """Sends periodic SetEntityState requests to patrol the obstacle."""

    def __init__(self) -> None:
        super().__init__("obstacle_mover")

        self.declare_parameter("entity_name", "dynamic_obstacle")
        self.declare_parameter("start_xy", [3.75, 0.0])
        self.declare_parameter("end_xy", [3.75, 3.0])
        self.declare_parameter("period_s", 14.0)
        self.declare_parameter("z", 0.0)
        self.declare_parameter("update_rate_hz", 10.0)

        self._client = self.create_client(
            SetEntityState, "/gazebo/set_entity_state")
        self._t0 = None
        self._service_warned = False
        self._inflight = False

        rate = float(self.get_parameter("update_rate_hz").value)
        self._timer = self.create_timer(1.0 / max(rate, 1.0), self._tick)
        self.get_logger().info("obstacle mover started")

    def _tick(self) -> None:
        if not self._client.service_is_ready():
            if not self._service_warned:
                self.get_logger().warn(
                    "/gazebo/set_entity_state not available yet (is the "
                    "gazebo_ros_state plugin in the world file?); waiting...")
                self._service_warned = True
            return
        self._service_warned = False
        if self._inflight:
            return  # don't pile up requests if Gazebo is slow

        now = self.get_clock().now().nanoseconds * 1e-9
        if self._t0 is None:
            self._t0 = now
        period = max(float(self.get_parameter("period_s").value), 0.5)
        # s(t) sweeps 0 -> 1 -> 0 sinusoidally
        s = 0.5 * (1.0 - math.cos(2.0 * math.pi * (now - self._t0) / period))

        start = [float(v) for v in self.get_parameter("start_xy").value]
        end = [float(v) for v in self.get_parameter("end_xy").value]

        req = SetEntityState.Request()
        req.state.name = str(self.get_parameter("entity_name").value)
        req.state.pose.position.x = start[0] + (end[0] - start[0]) * s
        req.state.pose.position.y = start[1] + (end[1] - start[1]) * s
        req.state.pose.position.z = float(self.get_parameter("z").value)
        req.state.pose.orientation.w = 1.0
        req.state.reference_frame = "world"

        self._inflight = True
        future = self._client.call_async(req)
        future.add_done_callback(self._on_done)

    def _on_done(self, future) -> None:
        self._inflight = False
        try:
            result = future.result()
            if not result.success:
                self.get_logger().warn(
                    "set_entity_state rejected (entity spawned yet?)")
        except Exception as exc:
            self.get_logger().error(f"set_entity_state failed: {exc}")


def main() -> None:
    rclpy.init()
    node = ObstacleMover()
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
