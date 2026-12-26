#pragma once

#include <filesystem>
#include <vector>

#include "wbc/control_common.hpp"

namespace wbc {

struct DlsParams {
  TaskGains task;
  PostureGains posture;
  double damping{0.05};  ///< lambda of the damped least squares inverse
};

/// Baseline: operational space PD, damped least squares inverse with a null
/// space posture term, inverse dynamics and torque clipping. It has no joint
/// limit handling and no obstacle avoidance.
class DlsController {
 public:
  explicit DlsController(const std::filesystem::path& urdf_path, const DlsParams& params = {});

  /// Obstacles are only used to report the clearance.
  [[nodiscard]] ControlOutput compute(const JointVector& q, const JointVector& dq,
                                      const TaskTarget& target,
                                      const std::vector<Obstacle>& obstacles = {});

  [[nodiscard]] const DlsParams& params() const { return params_; }
  [[nodiscard]] const RobotModel& robot() const { return robot_; }

 private:
  DlsParams params_;
  RobotModel robot_;
};

}  // namespace wbc
