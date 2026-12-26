#include "wbc/dls_controller.hpp"

#include <chrono>

#include <Eigen/Cholesky>

namespace wbc {

DlsController::DlsController(const std::filesystem::path& urdf_path, const DlsParams& params)
    : params_(params), robot_(urdf_path) {}

ControlOutput DlsController::compute(const JointVector& q, const JointVector& dq,
                                     const TaskTarget& target,
                                     const std::vector<Obstacle>& obstacles) {
  ControlOutput out;
  if (!q.allFinite() || !dq.allFinite()) {
    return out;
  }
  robot_.update(q, dq);
  // Timed like the QP solve: the control law only, without the model update.
  const auto start = std::chrono::steady_clock::now();
  const FrameJacobian& J = robot_.eeJacobian();

  Eigen::Matrix<double, 6, 6> gram = J * J.transpose();
  gram.diagonal().array() += params_.damping * params_.damping;
  const Eigen::Matrix<double, kDof, 6> J_pinv = gram.ldlt().solve(J).transpose();

  const Vector6 accel = taskAcceleration(robot_, dq, target, params_.task) -
                        robot_.eeJacobianDotTimesVelocity();
  const JointVector posture = postureAcceleration(q, dq, params_.posture);
  const JointVector ddq = J_pinv * accel + posture - J_pinv * (J * posture);

  const JointVector& h = robot_.nonlinearEffects();
  const JointVector& effort = robot_.limits().effort;
  const JointVector tau = robot_.massMatrix() * ddq + h;
  out.solved = tau.allFinite();
  out.tau = (out.solved ? tau : h).cwiseMax(-effort).cwiseMin(effort);
  out.ddq = robot_.massMatrix().llt().solve(out.tau - h);
  const auto stop = std::chrono::steady_clock::now();
  out.solve_time_us = std::chrono::duration<double, std::micro>(stop - start).count();
  out.min_clearance = minClearance(robot_, obstacles);
  return out;
}

}  // namespace wbc
