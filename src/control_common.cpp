#include "wbc/control_common.hpp"

#include <algorithm>

#include <pinocchio/spatial.hpp>

namespace wbc {
namespace {

Eigen::Vector3d saturate(const Eigen::Vector3d& v, double max_norm) {
  const double norm = v.norm();
  return norm > max_norm ? Eigen::Vector3d(v * (max_norm / norm)) : v;
}

}  // namespace

Vector6 poseError(const pinocchio::SE3& current, const pinocchio::SE3& desired) {
  Vector6 error;
  error.head<3>() = desired.translation() - current.translation();
  const Eigen::Matrix3d delta = desired.rotation() * current.rotation().transpose();
  error.tail<3>() = pinocchio::log3(delta);
  return error;
}

Vector6 taskAcceleration(const RobotModel& robot, const JointVector& dq, const TaskTarget& target,
                         const TaskGains& gains) {
  const Vector6 error = poseError(robot.eePose(), target.pose);
  const Vector6 velocity_error = target.twist - robot.eeJacobian() * dq;

  Vector6 accel = target.acceleration;
  accel.head<3>() += gains.kp_linear * saturate(error.head<3>(), gains.max_position_error) +
                     gains.kd_linear * velocity_error.head<3>();
  accel.tail<3>() += gains.kp_angular * saturate(error.tail<3>(), gains.max_rotation_error) +
                     gains.kd_angular * velocity_error.tail<3>();
  return accel;
}

JointVector postureAcceleration(const JointVector& q, const JointVector& dq,
                                const PostureGains& gains) {
  return gains.kp.cwiseProduct(gains.nominal - q) - gains.kd.cwiseProduct(dq);
}

double minClearance(const RobotModel& robot, const std::vector<Obstacle>& obstacles) {
  double clearance = std::numeric_limits<double>::infinity();
  const auto& spheres = robot.collisionSpheres();
  for (std::size_t i = 0; i < spheres.size(); ++i) {
    for (const Obstacle& obstacle : obstacles) {
      const double distance = (robot.collisionPosition(i) - obstacle.position).norm();
      clearance = std::min(clearance, distance - spheres[i].radius - obstacle.radius);
    }
  }
  return clearance;
}

}  // namespace wbc
