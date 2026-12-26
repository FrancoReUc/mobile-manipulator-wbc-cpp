#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include "wbc/control_common.hpp"

namespace wbc {

struct QpParams {
  TaskGains task;
  PostureGains posture;

  // Objective weights.
  double w_task_linear{100.0};
  double w_task_angular{30.0};
  double w_posture{0.2};        ///< posture PD, projected into the task null space
  double w_accel_base{0.05};    ///< ddq[0..2]; raise it to move the arm more
  double w_accel_arm{0.01};     ///< ddq[3..8]
  double w_torque{0.01};        ///< on tau / effort limit
  /// The acceleration costs pull ddq toward -accel_damping * dq, so that a
  /// heavily weighted joint comes to rest instead of coasting [1/s].
  double accel_damping{5.0};
  double slack_weight{1e6};     ///< quadratic penalty on constraint violation
  double null_space_damping{1e-4};

  double dt{0.001};  ///< control period used by the velocity bounds [s]

  // Joint limits.
  double position_margin{0.05};  ///< arm only [rad]
  double velocity_margin{0.02};  ///< [rad/s or m/s]
  double limit_gain{10.0};       ///< double pole of the position barrier [1/s]

  // Obstacle avoidance.
  double safety_margin{0.05};       ///< [m]
  double influence_distance{0.40};  ///< pairs farther than this are ignored [m]
  double cbf_gain{10.0};            ///< double pole of the distance barrier [1/s]
  int max_obstacle_constraints{40};

  // Solver.
  double solver_tolerance{1e-6};
  int max_iterations{100};
};

/// Acceleration level whole-body QP.
///
/// Variables: ddq (9), one slack per joint limit row (9) and one per obstacle
/// row (max_obstacle_constraints).
///
///   min  weighted task, posture, acceleration, torque and slack costs
///   s.t. -effort <= M ddq + h <= effort                        (hard)
///        lower(q, dq) <= ddq + slack_j <= upper(q, dq)         (soft)
///        n' J ddq + slack_o >= cbf_bound(q, dq, obstacle)      (soft)
///
/// The torque limits alone are always satisfiable and every other constraint
/// has a slack, so the problem is always feasible. The dimensions are fixed, so
/// the solver is warm started; unused obstacle rows are left unbounded.
class QpController {
 public:
  explicit QpController(const std::filesystem::path& urdf_path, const QpParams& params = {});
  ~QpController();
  QpController(QpController&&) noexcept;
  QpController& operator=(QpController&&) noexcept;

  [[nodiscard]] ControlOutput compute(const JointVector& q, const JointVector& dq,
                                      const TaskTarget& target,
                                      const std::vector<Obstacle>& obstacles = {});

  /// Forgets the warm start.
  void reset();

  [[nodiscard]] const QpParams& params() const;
  /// Kinematics and dynamics at the state of the last compute() call.
  [[nodiscard]] const RobotModel& robot() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace wbc
