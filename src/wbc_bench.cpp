// Latency benchmark of the whole-body QP: closed loop simulation of a moving
// end-effector target with four moving obstacles around the robot.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include "wbc/qp_controller.hpp"

namespace {

constexpr int kWarmup = 500;
constexpr int kObstacles = 4;
constexpr double kPi = std::numbers::pi;

struct Stats {
  double median, p95, p99, max, mean;
};

/// Percentiles with linear interpolation between samples.
Stats summarize(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  const auto percentile = [&](double fraction) {
    const double position = fraction * static_cast<double>(samples.size() - 1);
    const auto below = static_cast<std::size_t>(position);
    const std::size_t above = std::min(below + 1, samples.size() - 1);
    return std::lerp(samples[below], samples[above], position - static_cast<double>(below));
  };
  const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
  return {percentile(0.5), percentile(0.95), percentile(0.99), samples.back(),
          sum / static_cast<double>(samples.size())};
}

/// Figure-eight end-effector path in front of the robot.
wbc::TaskTarget targetAt(const pinocchio::SE3& start, double t) {
  const double w = 2.0 * kPi * 0.25;
  wbc::TaskTarget target{start};
  target.pose.translation() += Eigen::Vector3d(
      0.45 * std::sin(w * t), 0.35 * std::sin(2.0 * w * t), 0.15 * std::sin(w * t));
  target.twist.head<3>() << 0.45 * w * std::cos(w * t), 0.70 * w * std::cos(2.0 * w * t),
      0.15 * w * std::cos(w * t);
  target.acceleration.head<3>() << -0.45 * w * w * std::sin(w * t),
      -1.40 * w * w * std::sin(2.0 * w * t), -0.15 * w * w * std::sin(w * t);
  return target;
}

/// Four obstacles swinging toward the end-effector path and the base.
std::vector<wbc::Obstacle> obstaclesAt(const Eigen::Vector3d& center, double t) {
  struct Swing {
    Eigen::Vector3d offset, amplitude;
    double frequency, phase, radius;
  };
  const Swing swings[kObstacles] = {
      {{0.55, 0.00, 0.05}, {0.30, 0.00, 0.00}, 0.40, 0.0, 0.10},
      {{0.00, 0.75, 0.00}, {0.00, 0.35, 0.00}, 0.30, 1.0, 0.12},
      {{0.00, -0.20, 0.55}, {0.00, 0.20, 0.25}, 0.50, 2.0, 0.08},
      {{-0.30, -0.95, -0.60}, {0.10, 0.40, 0.00}, 0.25, 3.0, 0.15}};

  std::vector<wbc::Obstacle> obstacles;
  for (const Swing& s : swings) {
    const double w = 2.0 * kPi * s.frequency;
    obstacles.push_back({center + s.offset + std::sin(w * t + s.phase) * s.amplitude,
                         w * std::cos(w * t + s.phase) * s.amplitude, s.radius});
  }
  return obstacles;
}

std::string json(const Stats& s) {
  char text[200];
  std::snprintf(text, sizeof(text),
                "{\"median\": %.2f, \"p95\": %.2f, \"p99\": %.2f, \"max\": %.2f, \"mean\": %.2f}",
                s.median, s.p95, s.p99, s.max, s.mean);
  return text;
}

}  // namespace

int main(int argc, char** argv) {
  const int solves = argc > 1 ? std::atoi(argv[1]) : 5000;
  if (solves < 1) {
    std::fprintf(stderr, "usage: wbc_bench [number_of_solves]\n");
    return 1;
  }

  wbc::QpController controller(WBC_DEFAULT_URDF);
  const double dt = controller.params().dt;
  wbc::JointVector q = controller.params().posture.nominal;
  wbc::JointVector dq = wbc::JointVector::Zero();
  wbc::RobotModel plant(WBC_DEFAULT_URDF);
  plant.update(q, dq);
  const pinocchio::SE3 start = plant.eePose();

  std::vector<double> solve_us;
  std::vector<double> compute_us;
  solve_us.reserve(solves);
  compute_us.reserve(solves);
  int solved = 0;
  int with_active_obstacles = 0;
  int max_dropped = 0;
  double min_clearance = std::numeric_limits<double>::infinity();
  double base_travel = 0.0;

  for (int k = 0; k < kWarmup + solves; ++k) {
    const double t = k * dt;
    const wbc::TaskTarget target = targetAt(start, t);
    const std::vector<wbc::Obstacle> obstacles = obstaclesAt(start.translation(), t);

    const auto begin = std::chrono::steady_clock::now();
    const wbc::ControlOutput out = controller.compute(q, dq, target, obstacles);
    const auto end = std::chrono::steady_clock::now();

    if (k >= kWarmup) {
      solve_us.push_back(out.solve_time_us);
      compute_us.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
      solved += out.solved ? 1 : 0;
      with_active_obstacles += out.active_obstacle_constraints > 0 ? 1 : 0;
      max_dropped = std::max(max_dropped, out.dropped_obstacle_constraints);
      min_clearance = std::min(min_clearance, out.min_clearance);
      base_travel += dt * dq.head<2>().norm();
    }

    plant.update(q, dq);
    dq += dt * plant.massMatrix().llt().solve(out.tau - plant.nonlinearEffects());
    q += dt * dq;
  }

  const Stats solve = summarize(solve_us);
  const Stats compute = summarize(compute_us);
  const double success = static_cast<double>(solved) / solves;
  const double active = static_cast<double>(with_active_obstacles) / solves;

  const std::filesystem::path directory = WBC_OUTPUT_DIR;
  std::filesystem::create_directories(directory);

  std::ofstream samples(directory / "phase2_bench_samples.csv");
  samples << "solve_us,compute_us\n";
  for (std::size_t i = 0; i < solve_us.size(); ++i) {
    samples << solve_us[i] << ',' << compute_us[i] << '\n';
  }

  std::ofstream report(directory / "phase2_bench.json");
  report << "{\n"
         << "  \"build_type\": \"" << WBC_BUILD_TYPE << "\",\n"
         << "  \"num_solves\": " << solves << ",\n"
         << "  \"num_obstacles\": " << kObstacles << ",\n"
         << "  \"solve_time_us\": " << json(solve) << ",\n"
         << "  \"compute_time_us\": " << json(compute) << ",\n"
         << "  \"control_rate_hz\": " << 1e6 / solve.median << ",\n"
         << "  \"success_fraction\": " << success << ",\n"
         << "  \"active_obstacle_fraction\": " << active << ",\n"
         << "  \"max_dropped_obstacle_constraints\": " << max_dropped << ",\n"
         << "  \"min_clearance_m\": " << min_clearance << ",\n"
         << "  \"base_travel_m\": " << base_travel << "\n"
         << "}\n";
  report.close();
  samples.close();
  if (!report || !samples) {
    std::fprintf(stderr, "could not write the results\n");
    return 1;
  }

  std::printf("build %s, %d solves, %d obstacles\n", WBC_BUILD_TYPE, solves, kObstacles);
  std::printf("QP solve [us]:  %s\n", json(solve).c_str());
  std::printf("compute() [us]: %s\n", json(compute).c_str());
  std::printf("rate from median solve: %.0f Hz\n", 1e6 / solve.median);
  std::printf("solved %.4f, obstacle constraints active %.3f, max dropped %d\n", success, active,
              max_dropped);
  std::printf("min clearance %.3f m, base travel %.2f m\n", min_clearance, base_travel);
  std::printf("wrote outputs/phase2_bench.json\n");
  return 0;
}
