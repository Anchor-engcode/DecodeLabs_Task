"""Navigation orchestrator (finite state machine).

Implements the perception -> planning -> control loop and the PDF's
"stop or re-route" behavior:

    IDLE ----goal on /goal_pose----> PLANNING
    PLANNING --plan ok-------------> FOLLOWING
    PLANNING --plan empty----------> retry (max_plan_attempts) else IDLE
    FOLLOWING --/obstacle_alert True for > blocked_timeout_s--> PLANNING
               (obstacle refused to move: RE-ROUTE around it; the planner's
                live scan overlay marks the blocking cells occupied)
    FOLLOWING --periodic_replan_s elapsed--> PLANNING (silent refresh; keeps
               the path consistent with the continuously-updated map)
    FOLLOWING --/follower/goal_reached-----> IDLE (success)

While the alert is active but the timeout has not elapsed, the follower has
already stopped the robot (STOP behavior); if the obstacle clears, driving
resumes on the same path with no replan needed.

Publishes /nav_state (std_msgs/String) for debugging and RViz-side sanity.
"""
from __future__ import annotations

import math
from enum import Enum
from typing import Optional, Tuple

import rclpy
from rclpy.node import Node
from rclpy.time import Time

from geometry_msgs.msg import PoseStamped
from nav_msgs.srv import GetPlan
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformListener
from tf2_ros import LookupException, ConnectivityException, ExtrapolationException


class NavState(Enum):
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    FOLLOWING = "FOLLOWING"


class NavOrchestrator(Node):
    """Goal-to-goal mission FSM with stop / re-route handling."""

    def __init__(self) -> None:
        super().__init__("nav_orchestrator")

        self.declare_parameter("blocked_timeout_s", 3.0)
        self.declare_parameter("periodic_replan_s", 5.0)
        self.declare_parameter("max_plan_attempts", 3)
        self.declare_parameter("retry_delay_s", 2.0)
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("base_frame", "base_footprint")

        self._map_frame = str(self.get_parameter("map_frame").value)
        self._base_frame = str(self.get_parameter("base_frame").value)

        self._state = NavState.IDLE
        self._goal: Optional[PoseStamped] = None
        self._alert = False
        self._alert_since: Optional[float] = None
        self._last_plan_time: Optional[float] = None
        self._plan_attempts = 0
        self._retry_at: Optional[float] = None
        self._pending_future = None
        self._goal_started_at: Optional[float] = None

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self.create_subscription(PoseStamped, "goal_pose", self._on_goal, 10)
        self.create_subscription(Bool, "obstacle_alert", self._on_alert, 10)
        self.create_subscription(
            Bool, "follower/goal_reached", self._on_reached, 10)
        self._state_pub = self.create_publisher(String, "nav_state", 10)

        self._plan_client = self.create_client(GetPlan, "plan_path")
        self._timer = self.create_timer(0.2, self._tick)  # 5 Hz FSM
        self.get_logger().info(
            "orchestrator ready - send a goal with RViz '2D Goal Pose' "
            "(topic /goal_pose)")
        self._publish_state()

    # ------------------------------------------------------------ inputs --
    def _on_goal(self, msg: PoseStamped) -> None:
        self._goal = msg
        self._plan_attempts = 0
        self._retry_at = None
        self._goal_started_at = self._now()
        self.get_logger().info(
            f"new goal: ({msg.pose.position.x:.2f}, "
            f"{msg.pose.position.y:.2f}) -> planning")
        self._set_state(NavState.PLANNING)
        self._request_plan()

    def _on_alert(self, msg: Bool) -> None:
        if msg.data and not self._alert:
            self._alert_since = self._now()
        if not msg.data:
            self._alert_since = None
        self._alert = bool(msg.data)

    def _on_reached(self, msg: Bool) -> None:
        if msg.data and self._state == NavState.FOLLOWING:
            elapsed = (self._now() - self._goal_started_at
                       if self._goal_started_at else 0.0)
            self.get_logger().info(
                f"mission complete in {elapsed:.1f} s -> IDLE")
            self._goal = None
            self._set_state(NavState.IDLE)

    # ------------------------------------------------------------ FSM -----
    def _tick(self) -> None:
        now = self._now()

        if self._state == NavState.PLANNING:
            if self._retry_at is not None and now >= self._retry_at:
                self._retry_at = None
                self._request_plan()
            return

        if self._state != NavState.FOLLOWING:
            return

        # RE-ROUTE: obstacle has been blocking longer than the timeout.
        timeout = float(self.get_parameter("blocked_timeout_s").value)
        if (self._alert and self._alert_since is not None
                and now - self._alert_since > timeout):
            self.get_logger().warn(
                f"path blocked for > {timeout:.1f} s -> RE-ROUTING")
            self._alert_since = now  # avoid immediate re-trigger
            self._plan_attempts = 0
            self._set_state(NavState.PLANNING)
            self._request_plan()
            return

        # Periodic silent replan keeps the path in sync with a live map.
        period = float(self.get_parameter("periodic_replan_s").value)
        if (period > 0.0 and self._last_plan_time is not None
                and now - self._last_plan_time > period and not self._alert):
            self._request_plan(silent=True)

    # ------------------------------------------------------------ planning
    def _request_plan(self, silent: bool = False) -> None:
        if self._goal is None:
            self._set_state(NavState.IDLE)
            return
        if not self._plan_client.service_is_ready():
            if not silent:
                self.get_logger().warn("/plan_path not ready; retrying...")
                self._schedule_retry()
            return
        pose = self._robot_pose_stamped()
        if pose is None:
            if not silent:
                self.get_logger().warn("robot pose (TF) unavailable; retry...")
                self._schedule_retry(count_attempt=False)
            return

        req = GetPlan.Request()
        req.start = pose
        req.goal = self._goal
        req.tolerance = 0.2
        self._last_plan_time = self._now()
        self._pending_future = self._plan_client.call_async(req)
        self._pending_future.add_done_callback(
            lambda fut: self._on_plan_done(fut, silent))

    def _on_plan_done(self, future, silent: bool) -> None:
        try:
            response = future.result()
        except Exception as exc:  # service-level failure
            self.get_logger().error(f"plan service call failed: {exc}")
            response = None

        if response is not None and len(response.plan.poses) > 0:
            if not silent:
                self.get_logger().info(
                    f"plan received ({len(response.plan.poses)} poses) "
                    "-> FOLLOWING")
            self._set_state(NavState.FOLLOWING)
            return

        if silent:  # background refresh failed; keep current path
            return
        self._schedule_retry()

    def _schedule_retry(self, count_attempt: bool = True) -> None:
        if count_attempt:
            self._plan_attempts += 1
        max_attempts = int(self.get_parameter("max_plan_attempts").value)
        if self._plan_attempts >= max_attempts:
            self.get_logger().error(
                f"planning failed {max_attempts} times -> goal ABORTED")
            self._goal = None
            self._set_state(NavState.IDLE)
            return
        delay = float(self.get_parameter("retry_delay_s").value)
        self._retry_at = self._now() + delay
        self._set_state(NavState.PLANNING)
        self.get_logger().warn(
            f"plan attempt {self._plan_attempts}/{max_attempts} failed; "
            f"retrying in {delay:.1f} s")

    # ------------------------------------------------------------ helpers -
    def _robot_pose_stamped(self) -> Optional[PoseStamped]:
        try:
            t = self._tf_buffer.lookup_transform(
                self._map_frame, self._base_frame, Time())
        except (LookupException, ConnectivityException,
                ExtrapolationException):
            return None
        p = PoseStamped()
        p.header.frame_id = self._map_frame
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x = t.transform.translation.x
        p.pose.position.y = t.transform.translation.y
        p.pose.orientation = t.transform.rotation
        return p

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_state(self, state: NavState) -> None:
        if state != self._state:
            self.get_logger().info(f"state: {self._state.value} -> {state.value}")
        self._state = state
        self._publish_state()

    def _publish_state(self) -> None:
        self._state_pub.publish(String(data=self._state.value))


def main() -> None:
    rclpy.init()
    node = NavOrchestrator()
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
