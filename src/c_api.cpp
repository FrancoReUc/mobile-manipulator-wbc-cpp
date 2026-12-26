#include "wbc/c_api.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Geometry>

#include "wbc/dls_controller.hpp"
#include "wbc/qp_controller.hpp"

namespace {

constexpr int kObstacleSize = 7;

struct Inputs {
  wbc::JointVector q;
  wbc::JointVector dq;
  wbc::TaskTarget target;
  std::vector<wbc::Obstacle> obstacles;
};

bool allFinite(const double* values, int count) {
  return std::all_of(values, values + count, [](double v) { return std::isfinite(v); });
}

int parse(const double* q, const double* dq, const double* position, const double* quat_wxyz,
          const double* twist, const double* acceleration, const double* obstacles,
          int num_obstacles, Inputs& in) {
  if (q == nullptr || dq == nullptr || position == nullptr || quat_wxyz == nullptr ||
      (num_obstacles > 0 && obstacles == nullptr)) {
    return WBC_ERROR_NULL;
  }
  if (num_obstacles < 0) {
    return WBC_ERROR_ARGUMENT;
  }
  if (!allFinite(q, wbc::kDof) || !allFinite(dq, wbc::kDof) || !allFinite(position, 3) ||
      !allFinite(quat_wxyz, 4) || (twist != nullptr && !allFinite(twist, 6)) ||
      (acceleration != nullptr && !allFinite(acceleration, 6))) {
    return WBC_ERROR_NOT_FINITE;
  }

  in.q = Eigen::Map<const wbc::JointVector>(q);
  in.dq = Eigen::Map<const wbc::JointVector>(dq);
  const Eigen::Quaterniond quat(quat_wxyz[0], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3]);
  const double norm = quat.norm();
  if (!(norm > 1e-9) || !std::isfinite(norm)) {
    return WBC_ERROR_ARGUMENT;
  }
  in.target.pose = pinocchio::SE3(quat.normalized().toRotationMatrix(),
                                  Eigen::Map<const Eigen::Vector3d>(position));
  if (twist != nullptr) {
    in.target.twist = Eigen::Map<const wbc::Vector6>(twist);
  }
  if (acceleration != nullptr) {
    in.target.acceleration = Eigen::Map<const wbc::Vector6>(acceleration);
  }

  for (int i = 0; i < num_obstacles; ++i) {
    const double* o = obstacles + i * kObstacleSize;
    if (!allFinite(o, kObstacleSize)) {
      return WBC_ERROR_NOT_FINITE;
    }
    if (o[6] < 0.0) {
      return WBC_ERROR_ARGUMENT;
    }
    in.obstacles.push_back(
        {Eigen::Map<const Eigen::Vector3d>(o), Eigen::Map<const Eigen::Vector3d>(o + 3), o[6]});
  }
  return WBC_OK;
}

template <typename Controller>
int compute(void* handle, const double* q, const double* dq, const double* position,
            const double* quat_wxyz, const double* twist, const double* acceleration,
            const double* obstacles, int num_obstacles, double* tau_out, double* ddq_out,
            double* solve_time_us_out, double* min_clearance_out, int* solved_out) noexcept {
  if (tau_out != nullptr) {
    std::fill_n(tau_out, wbc::kDof, 0.0);
  }
  if (ddq_out != nullptr) {
    std::fill_n(ddq_out, wbc::kDof, 0.0);
  }
  if (solve_time_us_out != nullptr) {
    *solve_time_us_out = 0.0;
  }
  if (min_clearance_out != nullptr) {
    *min_clearance_out = std::numeric_limits<double>::infinity();
  }
  if (solved_out != nullptr) {
    *solved_out = 0;
  }
  if (handle == nullptr || tau_out == nullptr) {
    return WBC_ERROR_NULL;
  }

  try {
    Inputs in;
    const int status = parse(q, dq, position, quat_wxyz, twist, acceleration, obstacles,
                             num_obstacles, in);
    if (status != WBC_OK) {
      return status;
    }
    const wbc::ControlOutput out =
        static_cast<Controller*>(handle)->compute(in.q, in.dq, in.target, in.obstacles);
    Eigen::Map<wbc::JointVector>{tau_out} = out.tau;
    if (ddq_out != nullptr) {
      Eigen::Map<wbc::JointVector>{ddq_out} = out.ddq;
    }
    if (solve_time_us_out != nullptr) {
      *solve_time_us_out = out.solve_time_us;
    }
    if (min_clearance_out != nullptr) {
      *min_clearance_out = out.min_clearance;
    }
    if (solved_out != nullptr) {
      *solved_out = out.solved ? 1 : 0;
    }
    return WBC_OK;
  } catch (...) {
    return WBC_ERROR_INTERNAL;
  }
}

}  // namespace

extern "C" {

const char* wbc_version(void) { return "0.3.0"; }

void* wbc_qp_create(const char* urdf_path) {
  return wbc_qp_create_with_period(urdf_path, wbc::QpParams{}.dt);
}

void* wbc_qp_create_with_period(const char* urdf_path, double control_period_s) {
  if (urdf_path == nullptr || !std::isfinite(control_period_s)) {
    return nullptr;
  }
  try {
    wbc::QpParams params;
    params.dt = control_period_s;
    return new wbc::QpController(urdf_path, params);
  } catch (...) {
    return nullptr;
  }
}

void wbc_qp_destroy(void* handle) { delete static_cast<wbc::QpController*>(handle); }

void wbc_qp_reset(void* handle) {
  if (handle != nullptr) {
    static_cast<wbc::QpController*>(handle)->reset();
  }
}

void* wbc_dls_create(const char* urdf_path) {
  if (urdf_path == nullptr) {
    return nullptr;
  }
  try {
    return new wbc::DlsController(urdf_path);
  } catch (...) {
    return nullptr;
  }
}

void wbc_dls_destroy(void* handle) { delete static_cast<wbc::DlsController*>(handle); }

int wbc_qp_compute(void* handle, const double q[9], const double dq[9],
                   const double target_pos[3], const double target_quat_wxyz[4],
                   const double target_twist[6], const double target_acc[6],
                   const double* obstacles, int num_obstacles, double tau_out[9],
                   double ddq_out[9], double* solve_time_us_out, double* min_clearance_out,
                   int* solved_out) {
  return compute<wbc::QpController>(handle, q, dq, target_pos, target_quat_wxyz, target_twist,
                                    target_acc, obstacles, num_obstacles, tau_out, ddq_out,
                                    solve_time_us_out, min_clearance_out, solved_out);
}

int wbc_dls_compute(void* handle, const double q[9], const double dq[9],
                    const double target_pos[3], const double target_quat_wxyz[4],
                    const double target_twist[6], const double target_acc[6],
                    const double* obstacles, int num_obstacles, double tau_out[9],
                    double ddq_out[9], double* solve_time_us_out, double* min_clearance_out,
                    int* solved_out) {
  return compute<wbc::DlsController>(handle, q, dq, target_pos, target_quat_wxyz, target_twist,
                                     target_acc, obstacles, num_obstacles, tau_out, ddq_out,
                                     solve_time_us_out, min_clearance_out, solved_out);
}

}  // extern "C"
