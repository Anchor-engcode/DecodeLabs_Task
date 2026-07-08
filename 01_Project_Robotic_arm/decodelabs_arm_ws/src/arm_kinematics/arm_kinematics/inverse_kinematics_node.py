"""Inverse Kinematics node.

Solves IK for an XYZ+RPY target with the pure-Python DLS solver and,
optionally, executes the solution through the arm_controller
FollowJointTrajectory action using quintic time scaling.

Run (solve only):
    ros2 run arm_kinematics ik_node --ros-args \
        -p x:=0.45 -p y:=0.0 -p z:=0.50 -p roll:=3.1416 -p pitch:=0.0 -p yaw:=0.0

Run (solve + execute in Gazebo):
    ros2 run arm_kinematics ik_node --ros-args \
        -p x:=0.45 -p y:=0.0 -p z:=0.50 -p roll:=3.1416 -p execute:=true
"""
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from arm_kinematics.kinematics import (JOINT_NAMES, forward_kinematics,
                                       inverse_kinematics, make_target)


def quintic_profile(q_start, q_end, duration, dt=0.02):
    """Quintic (minimum-jerk) joint-space interpolation.

    s(tau) = 10 tau^3 - 15 tau^4 + 6 tau^5 gives zero velocity AND zero
    acceleration at both endpoints -> smooth, spline-quality motion.
    Returns list of (t, q, qdot).
    """
    q_start = np.asarray(q_start)
    q_end = np.asarray(q_end)
    samples = []
    n = max(2, int(duration / dt) + 1)
    for k in range(n):
        t = min(duration, k * dt)
        tau = t / duration
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        s_dot = (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / duration
        q = q_start + s * (q_end - q_start)
        qd = s_dot * (q_end - q_start)
        samples.append((t, q, qd))
    return samples


class InverseKinematicsNode(Node):

    def __init__(self):
        super().__init__('ik_node')
        self.declare_parameter('use_sim_time', True)
        self.declare_parameter('x', 0.45)
        self.declare_parameter('y', 0.0)
        self.declare_parameter('z', 0.50)
        self.declare_parameter('roll', 3.1416)
        self.declare_parameter('pitch', 0.0)
        self.declare_parameter('yaw', 0.0)
        self.declare_parameter('execute', False)
        self.declare_parameter('duration', 4.0)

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
        p = self.get_parameter
        x = p('x').value
        y = p('y').value
        z = p('z').value
        roll = p('roll').value
        pitch = p('pitch').value
        yaw = p('yaw').value
        execute = p('execute').value
        duration = p('duration').value

        target = make_target(x, y, z, roll, pitch, yaw)
        self.get_logger().info(
            f'IK target: xyz=[{x:.3f} {y:.3f} {z:.3f}] '
            f'rpy=[{roll:.3f} {pitch:.3f} {yaw:.3f}]')

        # Wait briefly for a joint state so we can seed near the current pose.
        deadline = self.get_clock().now().nanoseconds + int(3e9)
        while self._current_q is None and rclpy.ok() and \
                self.get_clock().now().nanoseconds < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)

        seed = self._current_q if self._current_q is not None \
            else np.zeros(len(JOINT_NAMES))

        q_sol, success = inverse_kinematics(target, q_seed=seed)
        if not success:
            self.get_logger().error(
                'IK FAILED after all restarts — target likely outside the '
                'workspace or unreachable at that orientation.')
            self.get_logger().error(f'Best attempt: {np.round(q_sol, 4)}')
            return 1

        T_check = forward_kinematics(q_sol)
        residual = np.linalg.norm(T_check[:3, 3] - target[:3, 3])
        self.get_logger().info('IK SUCCESS')
        for name, val in zip(JOINT_NAMES, q_sol):
            self.get_logger().info(f'  {name} = {val:+.4f} rad '
                                   f'({np.degrees(val):+.2f} deg)')
        self.get_logger().info(f'FK verification residual: {residual * 1000:.3f} mm')

        if not execute:
            return 0

        if self._current_q is None:
            self.get_logger().error(
                'No /joint_states received — is the simulation running?')
            return 1

        if not self._client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('arm_controller action server unavailable.')
            return 1

        traj = JointTrajectory()
        traj.joint_names = list(JOINT_NAMES)
        for t, q, qd in quintic_profile(self._current_q, q_sol, duration):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.velocities = [float(v) for v in qd]
            pt.time_from_start = Duration(
                sec=int(t), nanosec=int((t - int(t)) * 1e9))
            traj.points.append(pt)

        goal = FollowJointTrajectory.Goal()
        goal.trajectory = traj

        self.get_logger().info(
            f'Executing quintic trajectory: {len(traj.points)} waypoints '
            f'over {duration:.1f} s')
        send_future = self._client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error('Trajectory goal rejected.')
            return 1

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        code = result_future.result().result.error_code
        if code == FollowJointTrajectory.Result.SUCCESSFUL:
            self.get_logger().info('Trajectory executed successfully.')
            return 0
        self.get_logger().error(f'Trajectory failed with error code {code}.')
        return 1


def main(args=None):
    rclpy.init(args=args)
    node = InverseKinematicsNode()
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
