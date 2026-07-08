"""Forward Kinematics node.

Subscribes to /joint_states, computes the world->tool0 pose with the pure-
Python FK model and publishes it on /fk/tool0_pose (geometry_msgs/PoseStamped).

Run:
    ros2 run arm_kinematics fk_node
    ros2 topic echo /fk/tool0_pose
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState

from arm_kinematics.kinematics import (JOINT_NAMES, forward_kinematics,
                                       matrix_to_quaternion)


class ForwardKinematicsNode(Node):

    def __init__(self):
        super().__init__('fk_node')
        self.declare_parameter('use_sim_time', True)

        self._pub = self.create_publisher(PoseStamped, '/fk/tool0_pose', 10)
        self._sub = self.create_subscription(
            JointState, '/joint_states', self._joint_state_cb, 10)

        self._last_log_time = self.get_clock().now()
        self.get_logger().info('FK node ready — listening on /joint_states')

    def _joint_state_cb(self, msg: JointState):
        name_to_pos = dict(zip(msg.name, msg.position))
        try:
            q = np.array([name_to_pos[j] for j in JOINT_NAMES])
        except KeyError:
            return  # message from another source (e.g. incomplete state)

        T = forward_kinematics(q)
        quat = matrix_to_quaternion(T[:3, :3])

        pose = PoseStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = 'world'
        pose.pose.position.x = float(T[0, 3])
        pose.pose.position.y = float(T[1, 3])
        pose.pose.position.z = float(T[2, 3])
        pose.pose.orientation.x = float(quat[0])
        pose.pose.orientation.y = float(quat[1])
        pose.pose.orientation.z = float(quat[2])
        pose.pose.orientation.w = float(quat[3])
        self._pub.publish(pose)

        now = self.get_clock().now()
        if (now - self._last_log_time).nanoseconds > 1e9:
            self._last_log_time = now
            self.get_logger().info(
                f'tool0 @ x={T[0, 3]:+.3f} y={T[1, 3]:+.3f} z={T[2, 3]:+.3f} m')


def main(args=None):
    rclpy.init(args=args)
    node = ForwardKinematicsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
