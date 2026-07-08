// pick_and_place.cpp
// DecodeLabs Project 1 — collision-aware pick-and-place demo.
//
// Pipeline (matches the Input-Process-Output model from the project brief):
//   INPUT   : goal poses in the "world" frame (SE(3) targets)
//   PROCESS : OMPL (RRTConnect) global plans + Cartesian linear segments,
//             validated against the FCL planning scene (table + target box)
//   OUTPUT  : FollowJointTrajectory goals executed by ros2_control in Gazebo
//
// Run (after `ros2 launch arm_bringup sim_bringup.launch.py`):
//   ros2 run arm_motion pick_and_place

#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/pose.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>
#include <tf2/LinearMath/Quaternion.h>

namespace
{
constexpr char kPlanningGroup[] = "arm";
constexpr char kBaseFrame[] = "world";
constexpr char kEefLink[] = "tool0";

// Scene geometry — must stay consistent with arm_gazebo/worlds/pick_place.world
constexpr double kTableX = 0.45, kTableY = 0.00, kTableTop = 0.30;
constexpr double kTableSx = 0.50, kTableSy = 0.50, kTableSz = 0.30;
constexpr double kBoxSize = 0.05;
// 4 mm clearance above the table so the resting box is not flagged as
// "in collision" with the table surface by FCL.
constexpr double kBoxZ = kTableTop + kBoxSize / 2.0 + 0.004;   // 0.329
constexpr double kPickX = 0.45, kPickY = 0.00;
constexpr double kPlaceX = 0.45, kPlaceY = 0.18;

constexpr double kGraspZ = 0.370;      // tool0 height while "grasping"
constexpr double kPreGraspZ = 0.470;   // approach / retreat height
constexpr double kPlaceZ = 0.374;      // tool0 height while releasing

geometry_msgs::msg::Pose makeDownwardPose(double x, double y, double z)
{
  // Tool Z-axis pointing straight down: rotate tool0 frame pi about X.
  tf2::Quaternion q;
  q.setRPY(M_PI, 0.0, 0.0);

  geometry_msgs::msg::Pose pose;
  pose.orientation.x = q.x();
  pose.orientation.y = q.y();
  pose.orientation.z = q.z();
  pose.orientation.w = q.w();
  pose.position.x = x;
  pose.position.y = y;
  pose.position.z = z;
  return pose;
}

std::vector<moveit_msgs::msg::CollisionObject> buildScene()
{
  std::vector<moveit_msgs::msg::CollisionObject> objects;

  // --- work table ---
  moveit_msgs::msg::CollisionObject table;
  table.id = "work_table";
  table.header.frame_id = kBaseFrame;

  shape_msgs::msg::SolidPrimitive table_shape;
  table_shape.type = shape_msgs::msg::SolidPrimitive::BOX;
  table_shape.dimensions = {kTableSx, kTableSy, kTableSz};

  geometry_msgs::msg::Pose table_pose;
  table_pose.orientation.w = 1.0;
  table_pose.position.x = kTableX;
  table_pose.position.y = kTableY;
  table_pose.position.z = kTableSz / 2.0;

  table.primitives.push_back(table_shape);
  table.primitive_poses.push_back(table_pose);
  table.operation = moveit_msgs::msg::CollisionObject::ADD;
  objects.push_back(table);

  // --- target box ---
  moveit_msgs::msg::CollisionObject box;
  box.id = "target_box";
  box.header.frame_id = kBaseFrame;

  shape_msgs::msg::SolidPrimitive box_shape;
  box_shape.type = shape_msgs::msg::SolidPrimitive::BOX;
  box_shape.dimensions = {kBoxSize, kBoxSize, kBoxSize};

  geometry_msgs::msg::Pose box_pose;
  box_pose.orientation.w = 1.0;
  box_pose.position.x = kPickX;
  box_pose.position.y = kPickY;
  box_pose.position.z = kBoxZ;

  box.primitives.push_back(box_shape);
  box.primitive_poses.push_back(box_pose);
  box.operation = moveit_msgs::msg::CollisionObject::ADD;
  objects.push_back(box);

  return objects;
}
}  // namespace

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);
  options.parameter_overrides({rclcpp::Parameter("use_sim_time", true)});
  auto node = rclcpp::Node::make_shared("pick_and_place", options);
  auto logger = node->get_logger();

  // MoveGroupInterface needs a spinning node for its internal action clients.
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  std::thread spin_thread([&executor]() {executor.spin();});

  moveit::planning_interface::MoveGroupInterface move_group(node, kPlanningGroup);
  moveit::planning_interface::PlanningSceneInterface scene;

  move_group.setPoseReferenceFrame(kBaseFrame);
  move_group.setEndEffectorLink(kEefLink);
  move_group.setPlannerId("RRTConnectkConfigDefault");
  move_group.setPlanningTime(10.0);
  move_group.setNumPlanningAttempts(10);
  move_group.setMaxVelocityScalingFactor(0.4);
  move_group.setMaxAccelerationScalingFactor(0.4);
  move_group.setGoalPositionTolerance(0.005);
  move_group.setGoalOrientationTolerance(0.02);

  RCLCPP_INFO(logger, "Planning frame : %s", move_group.getPlanningFrame().c_str());
  RCLCPP_INFO(logger, "EEF link       : %s", move_group.getEndEffectorLink().c_str());

  // ------------------------------------------------------------------
  // 1. Populate the planning scene (mirror of the Gazebo world).
  // ------------------------------------------------------------------
  scene.applyCollisionObjects(buildScene());
  RCLCPP_INFO(logger, "Planning scene populated: work_table + target_box");
  rclcpp::sleep_for(std::chrono::milliseconds(500));

  // Helper: plan + execute to a pose goal (global OMPL plan).
  auto go_to_pose = [&](const geometry_msgs::msg::Pose & pose,
      const std::string & label) -> bool {
      move_group.setStartStateToCurrentState();
      move_group.setPoseTarget(pose);

      moveit::planning_interface::MoveGroupInterface::Plan plan;
      if (move_group.plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
        RCLCPP_ERROR(logger, "[%s] planning FAILED", label.c_str());
        return false;
      }
      if (move_group.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
        RCLCPP_ERROR(logger, "[%s] execution FAILED", label.c_str());
        return false;
      }
      RCLCPP_INFO(logger, "[%s] done", label.c_str());
      return true;
    };

  // Helper: straight-line Cartesian segment to a pose (approach / retreat).
  auto cartesian_to = [&](const geometry_msgs::msg::Pose & pose,
      const std::string & label) -> bool {
      move_group.setStartStateToCurrentState();
      std::vector<geometry_msgs::msg::Pose> waypoints{pose};

      moveit_msgs::msg::RobotTrajectory trajectory;
      const double eef_step = 0.005;       // 5 mm resolution
      const double jump_threshold = 0.0;   // disabled (validated scene)
      double fraction = move_group.computeCartesianPath(
        waypoints, eef_step, jump_threshold, trajectory);

      if (fraction < 0.95) {
        RCLCPP_ERROR(logger, "[%s] Cartesian path only %.0f%% complete",
          label.c_str(), fraction * 100.0);
        return false;
      }
      if (move_group.execute(trajectory) !=
        moveit::core::MoveItErrorCode::SUCCESS)
      {
        RCLCPP_ERROR(logger, "[%s] execution FAILED", label.c_str());
        return false;
      }
      RCLCPP_INFO(logger, "[%s] done (%.0f%%)", label.c_str(), fraction * 100.0);
      return true;
    };

  bool ok = true;

  // ------------------------------------------------------------------
  // 2. Move to the named 'ready' configuration.
  // ------------------------------------------------------------------
  move_group.setStartStateToCurrentState();
  move_group.setNamedTarget("ready");
  moveit::planning_interface::MoveGroupInterface::Plan ready_plan;
  ok = (move_group.plan(ready_plan) == moveit::core::MoveItErrorCode::SUCCESS) &&
    (move_group.execute(ready_plan) == moveit::core::MoveItErrorCode::SUCCESS);
  if (!ok) {
    RCLCPP_FATAL(logger, "Could not reach 'ready' state, aborting demo.");
    rclcpp::shutdown();
    spin_thread.join();
    return 1;
  }
  RCLCPP_INFO(logger, "[ready] done");

  // ------------------------------------------------------------------
  // 3. PICK: pre-grasp -> linear descend -> attach -> linear retreat.
  // ------------------------------------------------------------------
  ok = ok && go_to_pose(makeDownwardPose(kPickX, kPickY, kPreGraspZ), "pick.pregrasp");
  ok = ok && cartesian_to(makeDownwardPose(kPickX, kPickY, kGraspZ), "pick.approach");

  if (ok) {
    move_group.attachObject("target_box", kEefLink,
      {"tool0", "wrist_3_link"});
    RCLCPP_INFO(logger, "[pick.attach] target_box attached to %s", kEefLink);
    rclcpp::sleep_for(std::chrono::milliseconds(500));
  }

  ok = ok && cartesian_to(makeDownwardPose(kPickX, kPickY, kPreGraspZ), "pick.retreat");

  // ------------------------------------------------------------------
  // 4. PLACE: transit -> linear descend -> detach -> linear retreat.
  // ------------------------------------------------------------------
  ok = ok && go_to_pose(makeDownwardPose(kPlaceX, kPlaceY, kPreGraspZ), "place.transit");
  ok = ok && cartesian_to(makeDownwardPose(kPlaceX, kPlaceY, kPlaceZ), "place.approach");

  if (ok) {
    move_group.detachObject("target_box");
    RCLCPP_INFO(logger, "[place.detach] target_box released");
    rclcpp::sleep_for(std::chrono::milliseconds(500));
  }

  ok = ok && cartesian_to(makeDownwardPose(kPlaceX, kPlaceY, kPreGraspZ), "place.retreat");

  // ------------------------------------------------------------------
  // 5. Return home.
  // ------------------------------------------------------------------
  if (ok) {
    move_group.setStartStateToCurrentState();
    move_group.setNamedTarget("ready");
    moveit::planning_interface::MoveGroupInterface::Plan home_plan;
    if (move_group.plan(home_plan) == moveit::core::MoveItErrorCode::SUCCESS) {
      move_group.execute(home_plan);
      RCLCPP_INFO(logger, "[return.ready] done");
    }
  }

  if (ok) {
    RCLCPP_INFO(logger, "==== PICK-AND-PLACE DEMO COMPLETED SUCCESSFULLY ====");
  } else {
    RCLCPP_ERROR(logger, "==== PICK-AND-PLACE DEMO FAILED — see log above ====");
  }

  rclcpp::shutdown();
  spin_thread.join();
  return ok ? 0 : 1;
}
