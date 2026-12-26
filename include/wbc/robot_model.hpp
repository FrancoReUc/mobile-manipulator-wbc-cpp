#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <pinocchio/multibody.hpp>

namespace wbc {

/// Degrees of freedom: base x, base y, base yaw and six arm joints.
inline constexpr int kDof = 9;

using JointVector = Eigen::Matrix<double, kDof, 1>;
using JointMatrix = Eigen::Matrix<double, kDof, kDof>;
using FrameJacobian = Eigen::Matrix<double, 6, kDof>;
using PointJacobian = Eigen::Matrix<double, 3, kDof>;
using Vector6 = Eigen::Matrix<double, 6, 1>;

struct JointLimits {
  JointVector position_lower;
  JointVector position_upper;
  JointVector velocity;  ///< symmetric bound on |dq|
  JointVector effort;    ///< symmetric bound on |tau|
};

struct CollisionSphere {
  std::string name;
  double radius;
  pinocchio::JointIndex joint;  ///< joint that moves the sphere
  pinocchio::SE3 placement;     ///< sphere center in the joint frame
};

/// Kinematics and dynamics of the mobile manipulator.
///
/// Call update() with the current state, then read the results. All Cartesian
/// quantities are expressed in a frame aligned with the world frame
/// (Pinocchio LOCAL_WORLD_ALIGNED): twists are [linear; angular] at the point
/// of interest.
class RobotModel {
 public:
  /// Loads the URDF. Throws if it does not describe the expected robot.
  explicit RobotModel(const std::filesystem::path& urdf_path,
                      const std::string& ee_frame = "ee_link");

  void update(const JointVector& q, const JointVector& dq);

  [[nodiscard]] const pinocchio::SE3& eePose() const { return ee_pose_; }
  [[nodiscard]] const FrameJacobian& eeJacobian() const { return ee_jacobian_; }
  /// dJ * dq: end-effector classical acceleration when ddq is zero.
  [[nodiscard]] const Vector6& eeJacobianDotTimesVelocity() const { return ee_bias_accel_; }

  [[nodiscard]] const std::vector<CollisionSphere>& collisionSpheres() const { return spheres_; }
  [[nodiscard]] const Eigen::Vector3d& collisionPosition(std::size_t index) const {
    return sphere_positions_.at(index);
  }
  /// Translational Jacobian of a collision sphere center.
  [[nodiscard]] const PointJacobian& collisionJacobian(std::size_t index) const {
    return sphere_jacobians_.at(index);
  }
  /// dJ * dq of a collision sphere center: its acceleration when ddq is zero.
  [[nodiscard]] const Eigen::Vector3d& collisionBiasAcceleration(std::size_t index) const {
    return sphere_bias_accels_.at(index);
  }

  [[nodiscard]] const JointMatrix& massMatrix() const { return mass_matrix_; }
  /// h(q, dq): Coriolis, centrifugal and gravity torques.
  [[nodiscard]] const JointVector& nonlinearEffects() const { return bias_; }
  /// g(q): gravity torques.
  [[nodiscard]] JointVector gravity(const JointVector& q);

  [[nodiscard]] const JointLimits& limits() const { return limits_; }

 private:
  pinocchio::Model model_;
  pinocchio::Data data_;
  pinocchio::FrameIndex ee_frame_id_{};
  std::vector<CollisionSphere> spheres_;
  JointLimits limits_;

  pinocchio::SE3 ee_pose_{pinocchio::SE3::Identity()};
  FrameJacobian ee_jacobian_{FrameJacobian::Zero()};
  Vector6 ee_bias_accel_{Vector6::Zero()};
  std::vector<Eigen::Vector3d> sphere_positions_;
  std::vector<PointJacobian> sphere_jacobians_;
  std::vector<Eigen::Vector3d> sphere_bias_accels_;
  JointMatrix mass_matrix_{JointMatrix::Zero()};
  JointVector bias_{JointVector::Zero()};
};

}  // namespace wbc
