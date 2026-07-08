"""Smooth trajectory demo.

Chains several joint-space waypoints with quintic (minimum-jerk) segments and
streams the whole spline as ONE FollowJointTrajectory goal — demonstrating
smooth, time-parameterized position/velocity output as required by Project 1.

Run (with the simulation up):
    ros2 run arm_kinematics trajectory_demo
"""
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from arm_kinematics.kinematics import JOINT_NAMES

# Waypoint sequence (radians). Segment durations in seconds.
WAYPOINTS = [
    np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),        # home
    np.array([0.0, 0.6, 1.4, 0.0, 1.1416, 0.0]),     # ready (tool down)
    np.array([0.8, 0.6, 1.4, 0.0, 1.1416, 0.5]),     # sweep left
    np.array([-0.8, 0.4, 1.2, 0.0, 1.3, -0.5]),      # sweep right
    np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),        # home
]
SEGMENT_TIME = 3.0
DT = 0.02


def quintic_segment(q0, q1, t0, duration, dt):
    """Yield (t_abs, q, qdot) samples of a quintic segment, excluding t0."""
    n = int(duration / dt)
    for k in range(1, n + 1):
        t = min(duration, k * dt)
        tau = t / duration
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        s_dot = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / duration
        yield t0 + t, q0 + s * (q1 - q0), s_dot * (q1 - q0)


class TrajectoryDemo(Node):

    def __init__(self):
        super().__init__('trajectory_demo')
        self.declare_parameter('use_sim_time', True)
        self._current_q = None
        self._sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)
        self._client = ActionClient(
            self, FollowJointTrajectory,
            '/arm_controller/follow_joint_trajectory')

    def _joint_state_cb(self, msg: JointState):
        name_to_pos = dict(zip(msg.name, msg.position))
        try:
            self._current_q = np.array([name_to_pos[j] for j in JOINT_NAMES])
        except KeyError:
            pass

    def run(self):
        # Sync start with actual robot state.
        deadline = self.get_clock().now().nanoseconds + int(5e9)
        while self._current_q is None and rclpy.ok() and \
                self.get_clock().now().nanoseconds < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self._current_q is None:
            self.get_logger().error('No /joint_states — start the sim first.')
            return 1

        if not self._client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('arm_controller action server unavailable.')
            return 1

        waypoints = [self._current_q] + WAYPOINTS

        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)

        t_abs = 0.0
        first = JointTrajectoryPoint()
        first.positions = [float(v) for v in waypoints[0]]
        first.velocities = [0.0] * len(JOINT_NAMES)
        first.time_from_start = Duration(sec=0, nanosec=0)
        traj.points.append(first)

        for q0, q1 in zip(waypoints[:-1], waypoints[1:]):
            for t, q, qd in quintic_segment(q0, q1, t_abs, SEGMENT_TIME, DT):
                pt = JointTrajectoryPoint()
                pt.positions = [float(v) for v in q]
                pt.velocities = [float(v) for v in qd]
                pt.time_from_start = Duration(
                    sec=int(t), nanosec=int((t - int(t)) * 1e9))
                traj.points.append(pt)
            t_abs += SEGMENT_TIME

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        self.get_logger().info(
            f'Streaming quintic spline: {len(traj.points)} points, '
            f'{t_abs:.1f} s total')
        send_future = self._client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error('Goal rejected.')
            return 1

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        code = result_future.result().result.error_code
        if code == FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().info('Spline executed successfully.')
            return 0
        self.get_logger().error(f'Execution failed with error code {code}.')
        return 1


def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryDemo()
    try:
        rc = node.run()
    except KeyboardInterrupt:
        rc = 130
    finally:
        node.destroy_node()
        rclpy.shutdown()
    raise SystemExit(rc)


if __name__ == '__main__':
    main()
