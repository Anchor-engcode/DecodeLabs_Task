// move_to_pose.cpp
// Plan and execute a collision-free motion to an arbitrary SE(3) target.
//
// Examples:
//   ros2 run arm_motion move_to_pose \
//     --ros-args -p x:=0.45 -p y:=0.10 -p z:=0.50 -p roll:=3.1416 -p pitch:=0.0 -p yaw:=0.0
//
//   ros2 run arm_motion move_to_pose --ros-args -p named_target:=ready

#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/pose.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <rclcpp/rclcpp.hpp>
#include <tf2/LinearMath/Quaternion.h>

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  options.parameter_overrides({rclcpp::Parameter("use_sim_time", true)});
  auto node = rclcpp::Node::make_shared("move_to_pose", options);
  auto logger = node->get_logger();

  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spin_thread([&executor]() {executor.spin();});

  // ---- parameters (declare-if-absent so plain runs also work) ----
  auto get_double = [&](const std::string & name, double def) -> double {
      if (!node->has_parameter(name)) {
        node->declare_parameter(name, def);
      }
      return node->get_parameter(name).as_double();
    };
  auto get_string = [&](const std::string & name, const std::string & def) {
      if (!node->has_parameter(name)) {
        node->declare_parameter(name, def);
      }
      return node->get_parameter(name).as_string();
    };

  const std::string named_target = get_string("named_target", "");
  const double x = get_double("x", 0.45);
  const double y = get_double("y", 0.00);
  const double z = get_double("z", 0.50);
  const double roll = get_double("roll", M_PI);
  const double pitch = get_double("pitch", 0.0);
  const double yaw = get_double("yaw", 0.0);

  moveit::planning_interface::MoveGroupInterface move_group(node, "arm");
  move_group.setPoseReferenceFrame("world");
  move_group.setEndEffectorLink("tool0");
  move_group.setPlannerId("RRTConnectkConfigDefault");
  move_group.setPlanningTime(10.0);
  move_group.setNumPlanningAttempts(10);
  move_group.setMaxVelocityScalingFactor(0.5);
  move_group.setMaxAccelerationScalingFactor(0.5);
  move_group.setStartStateToCurrentState();

  if (!named_target.empty()) {
    RCLCPP_INFO(logger, "Target: named state '%s'", named_target.c_str());
    move_group.setNamedTarget(named_target);
  } else {
    tf2::Quaternion q;
    q.setRPY(roll, pitch, yaw);

    geometry_msgs::msg::Pose target;
    target.orientation.x = q.x();
    target.orientation.y = q.y();
    target.orientation.z = q.z();
    target.orientation.w = q.w();
    target.position.x = x;
    target.position.y = y;
    target.position.z = z;

    RCLCPP_INFO(logger,
      "Target pose: xyz=[%.3f %.3f %.3f]  rpy=[%.3f %.3f %.3f]",
      x, y, z, roll, pitch, yaw);
    move_group.setPoseTarget(target);
  }

  moveit::planning_interface::MoveGroupInterface::Plan plan;
  if (move_group.plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
    RCLCPP_ERROR(logger, "Planning FAILED (target unreachable or in collision).");
    rclcpp::shutdown();
    spin_thread.join();
    return 1;
  }

  // Report the IK solution MoveIt selected (final trajectory point).
  const auto & jt = plan.trajectory_.joint_trajectory;
  if (!jt.points.empty()) {
    const auto & q_sol = jt.points.back().positions;
    std::string s;
    for (size_t i = 0; i < q_sol.size(); ++i) {
      s += jt.joint_names[i] + "=" + std::to_string(q_sol[i]) + "  ";
    }
    RCLCPP_INFO(logger, "IK joint solution: %s", s.c_str());
    RCLCPP_INFO(logger, "Trajectory: %zu waypoints, duration %.2f s",
      jt.points.size(),
      jt.points.back().time_from_start.sec +
      jt.points.back().time_from_start.nanosec * 1e-9);
  }

  if (move_group.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
    RCLCPP_ERROR(logger, "Execution FAILED.");
    rclcpp::shutdown();
    spin_thread.join();
    return 1;
  }

  RCLCPP_INFO(logger, "Motion completed.");
  rclcpp::shutdown();
  spin_thread.join();
  return 0;
}
