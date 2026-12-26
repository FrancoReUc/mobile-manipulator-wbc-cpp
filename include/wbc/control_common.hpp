#pragma once

#include <limits>
#include <vector>

#include "wbc/robot_model.hpp"

namespace wbc {

/// Desired end-effector motion, expressed in the world-aligned frame.
struct TaskTarget {
  pinocchio::SE3 pose{pinocchio::SE3::Identity()};
  Vector6 twist{Vector6::Zero()};         ///< [linear; angular]
  Vector6 acceleration{Vector6::Zero()};  ///< feedforward, [linear; angular]
};

/// Moving spherical obstacle in the world frame.
struct Obstacle {
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  Eigen::Vector3d velocity{Eigen::Vector3d::Zero()};
  double radius{0.0};
};

/// Operational-space PD gains. The pose error is saturated before the gains are
/// applied, so a distant target gives a bounded approach speed.
struct TaskGains {
  double kp_linear{100.0};
  double kd_linear{20.0};
  double kp_angular{100.0};
  double kd_angular{20.0};
  double max_position_error{0.2};  ///< [m]
  double max_rotation_error{0.5};  ///< [rad]
};

struct PostureGains {
  JointVector nominal{(JointVector() << 0, 0, 0, 0, 0.5, 1.0, 0, 0.5, 0).finished()};
  JointVector kp{(JointVector() << 0, 0, 0, 10, 10, 10, 10, 10, 10).finished()};
  JointVector kd{(JointVector() << 6, 6, 6, 6, 6, 6, 6, 6, 6).finished()};
};

struct ControlOutput {
  JointVector tau{JointVector::Zero()};  ///< commanded torques, within effort limits
  JointVector ddq{JointVector::Zero()};  ///< accelerations: M ddq + h = tau
  bool solved{false};
  int iterations{0};
  double solve_time_us{0.0};
  /// min(distance - sphere radius - obstacle radius); +inf without obstacles.
  double min_clearance{std::numeric_limits<double>::infinity()};

  // Constraint diagnostics (QP controller only).
  int active_torque_limits{0};
  int active_joint_limits{0};
  int active_obstacle_constraints{0};
  int obstacle_constraints{0};          ///< obstacle rows in the QP
  int dropped_obstacle_constraints{0};  ///< pairs in range that did not fit
  double joint_slack_norm{0.0};         ///< [rad/s^2]
  double obstacle_slack_norm{0.0};      ///< [m/s^2]
};

/// Position error and world-aligned rotation vector from `current` to `desired`.
[[nodiscard]] Vector6 poseError(const pinocchio::SE3& current, const pinocchio::SE3& desired);

/// a_ff + Kp * pose_error + Kd * (v_des - v) for the state held by `robot`.
[[nodiscard]] Vector6 taskAcceleration(const RobotModel& robot, const JointVector& dq,
                                       const TaskTarget& target, const TaskGains& gains);

/// Posture PD: kp * (nominal - q) - kd * dq.
[[nodiscard]] JointVector postureAcceleration(const JointVector& q, const JointVector& dq,
                                              const PostureGains& gains);

/// Smallest surface distance between any collision sphere and any obstacle.
[[nodiscard]] double minClearance(const RobotModel& robot, const std::vector<Obstacle>& obstacles);

}  // namespace wbc
