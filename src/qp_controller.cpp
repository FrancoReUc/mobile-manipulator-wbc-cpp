#include "wbc/qp_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include <Eigen/Cholesky>
#include <proxsuite/proxqp/dense/dense.hpp>

namespace wbc {
namespace {

constexpr double kInfinity = 1e20;    // treated as unbounded by ProxQP
constexpr double kActiveDual = 1e-6;  // multiplier above which a row is active
constexpr int kArmStart = 3;

/// One linearized distance constraint: row * ddq >= bound.
struct BarrierRow {
  std::size_t pair;  // sphere and obstacle index, for a stable row order
  double urgency;    // smaller is more critical
  Eigen::Matrix<double, 1, kDof> row;
  double bound;
};

bool isFinite(const TaskTarget& target, const std::vector<Obstacle>& obstacles) {
  return target.pose.translation().allFinite() && target.pose.rotation().allFinite() &&
         target.twist.allFinite() && target.acceleration.allFinite() &&
         std::all_of(obstacles.begin(), obstacles.end(), [](const Obstacle& o) {
           return o.position.allFinite() && o.velocity.allFinite() && std::isfinite(o.radius);
         });
}

}  // namespace

struct QpController::Impl {
  Impl(const std::filesystem::path& urdf_path, const QpParams& p)
      : params(p),
        robot(urdf_path),
        obstacle_rows(p.max_obstacle_constraints),
        variables(2 * kDof + obstacle_rows),
        constraints(2 * kDof + obstacle_rows),
        qp(variables, 0, constraints),
        H(Eigen::MatrixXd::Zero(variables, variables)),
        g(Eigen::VectorXd::Zero(variables)),
        C(Eigen::MatrixXd::Zero(constraints, variables)),
        lower(Eigen::VectorXd::Constant(constraints, -kInfinity)),
        upper(Eigen::VectorXd::Constant(constraints, kInfinity)),
        slack_scale(1.0 / std::sqrt(p.slack_weight)) {
    // Slack variables are stored as slack / slack_scale, which keeps the
    // Hessian well conditioned: cost 0.5 * z^2 = 0.5 * slack_weight * slack^2.
    const int slacks = variables - kDof;
    H.bottomRightCorner(slacks, slacks).setIdentity();
    C.block(kDof, kDof, slacks, slacks).diagonal().setConstant(slack_scale);

    qp.settings.eps_abs = p.solver_tolerance;
    qp.settings.eps_rel = 0.0;
    qp.settings.max_iter = p.max_iterations;
    qp.settings.verbose = false;
  }

  void buildCost(const JointVector& q, const JointVector& dq, const TaskTarget& target) {
    const FrameJacobian& J = robot.eeJacobian();
    const JointMatrix& M = robot.massMatrix();

    // Task: || J ddq + dJ dq - a_des ||^2, weighted.
    const Vector6 residual =
        taskAcceleration(robot, dq, target, params.task) - robot.eeJacobianDotTimesVelocity();
    Vector6 weights;
    weights << Eigen::Vector3d::Constant(params.w_task_linear),
        Eigen::Vector3d::Constant(params.w_task_angular);
    JointMatrix hessian = J.transpose() * weights.asDiagonal() * J;
    JointVector gradient = -J.transpose() * weights.cwiseProduct(residual);

    // Posture, restricted to the (damped) null space of the task.
    Eigen::Matrix<double, 6, 6> gram = J * J.transpose();
    gram.diagonal().array() += params.null_space_damping;
    const JointMatrix N = JointMatrix::Identity() - J.transpose() * gram.ldlt().solve(J);
    const JointMatrix NtN = N.transpose() * N;
    hessian += params.w_posture * NtN;
    gradient -= params.w_posture * (NtN * postureAcceleration(q, dq, params.posture));

    // Acceleration regularization with separate base and arm weights.
    JointVector accel_weights;
    accel_weights << Eigen::Vector3d::Constant(params.w_accel_base),
        Vector6::Constant(params.w_accel_arm);
    hessian.diagonal() += accel_weights;
    gradient += params.accel_damping * accel_weights.cwiseProduct(dq);

    // Torque regularization: || (M ddq + h) / effort ||^2.
    const JointVector inverse_effort = robot.limits().effort.cwiseInverse();
    const JointMatrix scaled_mass = inverse_effort.asDiagonal() * M;
    hessian += params.w_torque * scaled_mass.transpose() * scaled_mass;
    gradient += params.w_torque * scaled_mass.transpose() *
                inverse_effort.cwiseProduct(robot.nonlinearEffects());

    H.topLeftCorner<kDof, kDof>() = hessian;
    g.head<kDof>() = gradient;
  }

  void buildTorqueLimits() {
    const JointVector& effort = robot.limits().effort;
    C.topLeftCorner<kDof, kDof>() = robot.massMatrix();
    lower.head<kDof>() = -effort - robot.nonlinearEffects();
    upper.head<kDof>() = effort - robot.nonlinearEffects();
  }

  void buildJointLimits(const JointVector& q, const JointVector& dq) {
    const JointLimits& limits = robot.limits();
    const double k = params.limit_gain;
    for (int i = 0; i < kDof; ++i) {
      // Velocity after one period stays inside the limit.
      const double v_max = limits.velocity[i] - params.velocity_margin;
      double lb = (-v_max - dq[i]) / params.dt;
      double ub = (v_max - dq[i]) / params.dt;

      if (i >= kArmStart) {
        // Second order barrier: h'' + 2 k h' + k^2 h >= 0 for both ends.
        const double q_min = limits.position_lower[i] + params.position_margin;
        const double q_max = limits.position_upper[i] - params.position_margin;
        const double position_lb = -2.0 * k * dq[i] + k * k * (q_min - q[i]);
        const double position_ub = -2.0 * k * dq[i] + k * k * (q_max - q[i]);
        // Position limits take priority when the two ranges do not overlap.
        lb = std::clamp(lb, position_lb, position_ub);
        ub = std::clamp(ub, position_lb, position_ub);
      }
      C(kDof + i, i) = 1.0;
      lower[kDof + i] = lb;
      upper[kDof + i] = ub;
    }
  }

  void buildObstacleConstraints(const JointVector& dq, const std::vector<Obstacle>& obstacles,
                                ControlOutput& out) {
    const double k = params.cbf_gain;
    const auto& spheres = robot.collisionSpheres();
    barriers.clear();
    for (std::size_t i = 0; i < spheres.size(); ++i) {
      for (std::size_t j = 0; j < obstacles.size(); ++j) {
        const Obstacle& obstacle = obstacles[j];
        const Eigen::Vector3d offset = robot.collisionPosition(i) - obstacle.position;
        const double distance = offset.norm();
        const double h = distance - spheres[i].radius - obstacle.radius - params.safety_margin;
        if (h > params.influence_distance) {
          continue;
        }
        const Eigen::Vector3d n =
            distance > 1e-9 ? Eigen::Vector3d(offset / distance) : Eigen::Vector3d::UnitZ();
        const PointJacobian& J = robot.collisionJacobian(i);
        const Eigen::Vector3d relative_velocity = J * dq - obstacle.velocity;
        const double h_dot = n.dot(relative_velocity);
        // Curvature term of the distance second derivative.
        const double tangential =
            (relative_velocity.squaredNorm() - h_dot * h_dot) / std::max(distance, 1e-3);
        // h'' + 2 k h' + k^2 h >= 0, obstacle acceleration taken as zero.
        const double bound = -n.dot(robot.collisionBiasAcceleration(i)) - tangential -
                             2.0 * k * h_dot - k * k * h;
        barriers.push_back({i * obstacles.size() + j, h + 2.0 * h_dot / k,
                            n.transpose() * J, bound});
      }
    }

    // Keep the most critical pairs, then restore pair order so that rows (and
    // their warm started multipliers) stay in place between calls.
    const std::size_t count = std::min<std::size_t>(barriers.size(), obstacle_rows);
    if (count < barriers.size()) {
      std::nth_element(barriers.begin(), barriers.begin() + count, barriers.end(),
                       [](const auto& a, const auto& b) { return a.urgency < b.urgency; });
      std::sort(barriers.begin(), barriers.begin() + count,
                [](const auto& a, const auto& b) { return a.pair < b.pair; });
    }
    out.obstacle_constraints = static_cast<int>(count);
    out.dropped_obstacle_constraints = static_cast<int>(barriers.size() - count);

    for (int row = 0; row < obstacle_rows; ++row) {
      const int index = 2 * kDof + row;
      if (row < static_cast<int>(count)) {
        C.row(index).head<kDof>() = barriers[row].row;
        lower[index] = barriers[row].bound;
      } else {
        C.row(index).head<kDof>().setZero();
        lower[index] = -kInfinity;
      }
    }
  }

  /// Runs the solver. Returns false if the result must not be used.
  bool solve(ControlOutput& out) {
    using proxsuite::proxqp::InitialGuessStatus;
    using proxsuite::nullopt;
    if (initialized) {
      qp.settings.initial_guess = InitialGuessStatus::WARM_START_WITH_PREVIOUS_RESULT;
      qp.update(H, g, nullopt, nullopt, C, lower, upper);
    } else {
      qp.settings.initial_guess = InitialGuessStatus::NO_INITIAL_GUESS;
      qp.init(H, g, nullopt, nullopt, C, lower, upper);
      initialized = true;
    }

    const auto start = std::chrono::steady_clock::now();
    qp.solve();
    const auto stop = std::chrono::steady_clock::now();
    out.solve_time_us = std::chrono::duration<double, std::micro>(stop - start).count();
    out.iterations = static_cast<int>(qp.results.info.iter);

    return qp.results.info.status == proxsuite::proxqp::QPSolverOutput::PROXQP_SOLVED &&
           qp.results.x.allFinite();
  }

  void fillDiagnostics(ControlOutput& out) const {
    const auto active = [this](int first, int count) {
      return static_cast<int>(
          (qp.results.z.segment(first, count).array().abs() > kActiveDual).count());
    };
    out.active_torque_limits = active(0, kDof);
    out.active_joint_limits = active(kDof, kDof);
    out.active_obstacle_constraints = active(2 * kDof, obstacle_rows);
    out.joint_slack_norm = slack_scale * qp.results.x.segment(kDof, kDof).norm();
    out.obstacle_slack_norm = slack_scale * qp.results.x.tail(obstacle_rows).norm();
  }

  QpParams params;
  RobotModel robot;
  int obstacle_rows;
  int variables;
  int constraints;
  proxsuite::proxqp::dense::QP<double> qp;
  Eigen::MatrixXd H;
  Eigen::VectorXd g;
  Eigen::MatrixXd C;
  Eigen::VectorXd lower;
  Eigen::VectorXd upper;
  double slack_scale;
  std::vector<BarrierRow> barriers;
  bool initialized{false};
};

QpController::QpController(const std::filesystem::path& urdf_path, const QpParams& params) {
  if (!(params.dt > 0.0) || !(params.slack_weight > 0.0) || params.max_obstacle_constraints < 0) {
    throw std::invalid_argument("invalid QP controller parameters");
  }
  impl_ = std::make_unique<Impl>(urdf_path, params);
}

QpController::~QpController() = default;
QpController::QpController(QpController&&) noexcept = default;
QpController& QpController::operator=(QpController&&) noexcept = default;

const QpParams& QpController::params() const { return impl_->params; }
const RobotModel& QpController::robot() const { return impl_->robot; }
void QpController::reset() { impl_->initialized = false; }

ControlOutput QpController::compute(const JointVector& q, const JointVector& dq,
                                    const TaskTarget& target,
                                    const std::vector<Obstacle>& obstacles) {
  ControlOutput out;
  // Without a valid state there is no model to compensate: command nothing.
  if (!q.allFinite() || !dq.allFinite()) {
    reset();
    return out;
  }

  Impl& impl = *impl_;
  impl.robot.update(q, dq);
  const JointVector& h = impl.robot.nonlinearEffects();
  const JointVector& effort = impl.robot.limits().effort;

  if (isFinite(target, obstacles)) {
    out.min_clearance = minClearance(impl.robot, obstacles);
    impl.buildCost(q, dq, target);
    impl.buildTorqueLimits();
    impl.buildJointLimits(q, dq);
    impl.buildObstacleConstraints(dq, obstacles, out);
    out.solved = impl.solve(out);
  }

  if (out.solved) {
    impl.fillDiagnostics(out);
    out.ddq = impl.qp.results.x.head<kDof>();
    // Removes the solver tolerance from the torque limits.
    out.tau = (impl.robot.massMatrix() * out.ddq + h).cwiseMax(-effort).cwiseMin(effort);
  } else {
    // Zero acceleration plus bias compensation, within the torque limits.
    reset();
    out.tau = h.cwiseMax(-effort).cwiseMin(effort);
    out.ddq = impl.robot.massMatrix().llt().solve(out.tau - h);
  }
  return out;
}

}  // namespace wbc
