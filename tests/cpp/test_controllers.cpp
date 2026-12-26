#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "wbc/dls_controller.hpp"
#include "wbc/qp_controller.hpp"

namespace {

using wbc::ControlOutput;
using wbc::JointVector;
using wbc::Obstacle;
using wbc::TaskTarget;

constexpr double kDt = 0.001;

const JointVector kHome = wbc::PostureGains{}.nominal;

struct State {
  JointVector q{kHome};
  JointVector dq{JointVector::Zero()};
};

/// Semi-implicit Euler step of the model dynamics under torque tau.
void step(wbc::RobotModel& plant, State& state, const JointVector& tau) {
  plant.update(state.q, state.dq);
  const JointVector ddq = plant.massMatrix().llt().solve(tau - plant.nonlinearEffects());
  state.dq += kDt * ddq;
  state.q += kDt * state.dq;
}

/// End-effector pose at configuration q.
pinocchio::SE3 poseAt(wbc::RobotModel& robot, const JointVector& q) {
  robot.update(q, JointVector::Zero());
  return robot.eePose();
}

class ControllerTest : public ::testing::Test {
 protected:
  TaskTarget reachableTarget() {
    JointVector q_goal = kHome;
    q_goal << 0.5, -0.3, 0.6, 0.4, 0.3, 1.3, 0.5, -0.3, 0.6;
    return {poseAt(plant_, q_goal)};
  }

  /// Far outside the arm workspace, rotated, above the robot.
  TaskTarget farTarget() {
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(2.5, Eigen::Vector3d(1, 1, 0).normalized()).toRotationMatrix();
    return {pinocchio::SE3(rotation, Eigen::Vector3d(-4.0, 3.0, 2.5))};
  }

  wbc::RobotModel plant_{WBC_DEFAULT_URDF};
};

void expectWithinEffort(const wbc::RobotModel& robot, const ControlOutput& out) {
  ASSERT_TRUE(out.tau.allFinite());
  ASSERT_TRUE(out.ddq.allFinite());
  EXPECT_TRUE((out.tau.cwiseAbs().array() <= robot.limits().effort.array() + 1e-9).all());
}

TEST_F(ControllerTest, QpConvergesToReachablePose) {
  wbc::QpController controller(WBC_DEFAULT_URDF);
  const TaskTarget target = reachableTarget();
  State state;
  const wbc::Vector6 initial = wbc::poseError(poseAt(plant_, state.q), target.pose);

  for (int k = 0; k < 4000; ++k) {
    const ControlOutput out = controller.compute(state.q, state.dq, target);
    ASSERT_TRUE(out.solved) << "step " << k;
    step(plant_, state, out.tau);
  }
  const wbc::Vector6 final = wbc::poseError(poseAt(plant_, state.q), target.pose);
  EXPECT_GT(initial.head<3>().norm(), 0.3);
  EXPECT_GT(initial.tail<3>().norm(), 0.3);
  EXPECT_LT(final.head<3>().norm(), 0.005);
  EXPECT_LT(final.tail<3>().norm(), 0.01);
  EXPECT_LT(state.dq.norm(), 0.05);
}

TEST_F(ControllerTest, QpRespectsLimitsUnderAggressiveCommands) {
  wbc::QpParams params;
  params.task = {900.0, 40.0, 900.0, 40.0, 1.0, 2.0};  // much stiffer than default
  wbc::QpController controller(WBC_DEFAULT_URDF, params);
  const wbc::JointLimits limits = controller.robot().limits();

  // Opposite far targets, switched while the robot is moving fast.
  TaskTarget targets[2] = {farTarget(), farTarget()};
  targets[1].pose.translation() << 3.0, -2.0, -1.0;
  targets[1].pose.rotation().transposeInPlace();

  State state;
  double min_position_room = std::numeric_limits<double>::infinity();
  double max_velocity_ratio = 0.0;
  int active_limits = 0;
  int failures = 0;
  for (int k = 0; k < 6000; ++k) {
    const ControlOutput out = controller.compute(state.q, state.dq, targets[(k / 1500) % 2]);
    failures += out.solved ? 0 : 1;
    active_limits += out.active_joint_limits;
    expectWithinEffort(controller.robot(), out);
    step(plant_, state, out.tau);

    max_velocity_ratio =
        std::max(max_velocity_ratio, state.dq.cwiseAbs().cwiseQuotient(limits.velocity).maxCoeff());
    for (int i = 3; i < wbc::kDof; ++i) {
      min_position_room = std::min({min_position_room, state.q[i] - limits.position_lower[i],
                                    limits.position_upper[i] - state.q[i]});
    }
  }
  EXPECT_EQ(failures, 0);
  EXPECT_GT(active_limits, 0);  // the commands really hit the limits
  EXPECT_LE(max_velocity_ratio, 1.0);
  EXPECT_GE(min_position_room, 0.0);
}

/// Obstacle moving horizontally toward the end-effector sphere.
Obstacle approaching(const Eigen::Vector3d& goal, double time) {
  const Eigen::Vector3d velocity(-0.4, 0.0, 0.0);
  const Eigen::Vector3d start = goal + Eigen::Vector3d(0.7, 0.0, 0.0);
  return {start + time * velocity, velocity, 0.10};
}

TEST_F(ControllerTest, ApproachingObstacleCausesRepulsiveAcceleration) {
  wbc::QpController with_obstacle(WBC_DEFAULT_URDF);
  wbc::QpController without(WBC_DEFAULT_URDF);
  const TaskTarget target{poseAt(plant_, kHome)};

  const std::size_t tip = plant_.collisionSpheres().size() - 1;
  const Eigen::Vector3d center = plant_.collisionPosition(tip);
  const Eigen::Vector3d direction = Eigen::Vector3d::UnitX();
  const double gap = plant_.collisionSpheres()[tip].radius + 0.10 + 0.08;
  const Obstacle obstacle{center + gap * direction, -0.5 * direction, 0.10};

  const State state;
  const ControlOutput free = without.compute(state.q, state.dq, target);
  const ControlOutput avoid = with_obstacle.compute(state.q, state.dq, target, {obstacle});
  ASSERT_TRUE(free.solved);
  ASSERT_TRUE(avoid.solved);
  EXPECT_GT(avoid.active_obstacle_constraints, 0);
  EXPECT_NEAR(avoid.min_clearance, 0.08, 0.05);

  const wbc::PointJacobian J = with_obstacle.robot().collisionJacobian(tip);
  const double toward_free = direction.dot(J * free.ddq);
  const double toward_avoid = direction.dot(J * avoid.ddq);
  EXPECT_LT(toward_avoid, -1.0);
  EXPECT_LT(toward_avoid, toward_free - 1.0);
}

TEST_F(ControllerTest, ClosedLoopKeepsClearanceFromMovingObstacle) {
  wbc::QpController controller(WBC_DEFAULT_URDF);
  wbc::DlsController baseline(WBC_DEFAULT_URDF);
  const TaskTarget target{poseAt(plant_, kHome)};
  const Eigen::Vector3d goal = target.pose.translation();

  const auto run = [&](auto& law) {
    State state;
    double clearance = std::numeric_limits<double>::infinity();
    for (int k = 0; k < 3000; ++k) {
      // The obstacle crosses the target and keeps going through the robot side.
      const Obstacle obstacle = approaching(goal, std::min(k * kDt, 2.5));
      const ControlOutput out = law.compute(state.q, state.dq, target, {obstacle});
      EXPECT_TRUE(out.solved);
      clearance = std::min(clearance, out.min_clearance);
      step(plant_, state, out.tau);
    }
    return clearance;
  };

  EXPECT_GT(run(controller), 0.0);
  EXPECT_LT(run(baseline), 0.0);  // the scenario does collide without avoidance
}

TEST_F(ControllerTest, BaseWeightShiftsMotionToTheArm) {
  TaskTarget target{poseAt(plant_, kHome)};
  target.pose.translation() += Eigen::Vector3d(0.25, 0.15, 0.0);

  const auto travel = [&](double base_weight) {
    wbc::QpParams params;
    params.w_accel_base = base_weight;
    wbc::QpController controller(WBC_DEFAULT_URDF, params);
    State state;
    double base = 0.0;
    double arm = 0.0;
    for (int k = 0; k < 2000; ++k) {
      const ControlOutput out = controller.compute(state.q, state.dq, target);
      EXPECT_TRUE(out.solved);
      step(plant_, state, out.tau);
      base += kDt * state.dq.head<2>().norm();
      arm += kDt * state.dq.tail<6>().norm();
    }
    EXPECT_LT(wbc::poseError(poseAt(plant_, state.q), target.pose).head<3>().norm(), 0.05);
    return std::pair{base, arm};
  };

  const auto [base_light, arm_light] = travel(0.01);
  const auto [base_heavy, arm_heavy] = travel(50.0);
  EXPECT_LT(base_heavy, 0.8 * base_light);
  EXPECT_GT(arm_heavy, 1.8 * arm_light);
}

TEST_F(ControllerTest, StaysFeasibleWithConflictingConstraints) {
  wbc::QpController controller(WBC_DEFAULT_URDF);
  const wbc::JointLimits limits = controller.robot().limits();
  const TaskTarget target = farTarget();

  // Shoulder and elbow next to their limits while obstacles press on the arm
  // from two sides and the task pulls away.
  State state;
  state.q[4] = limits.position_upper[4] - 0.06;
  state.q[5] = limits.position_upper[5] - 0.06;
  plant_.update(state.q, state.dq);
  const Eigen::Vector3d tip = plant_.collisionPosition(plant_.collisionSpheres().size() - 1);

  int failures = 0;
  double slack = 0.0;
  for (int k = 0; k < 3000; ++k) {
    const double sway = 0.25 + 0.15 * std::sin(8.0 * k * kDt);
    const std::vector<Obstacle> obstacles{
        {tip + Eigen::Vector3d(0.0, 0.0, sway), {0.0, 0.0, 1.2 * std::cos(8.0 * k * kDt)}, 0.15},
        {tip - Eigen::Vector3d(0.0, 0.0, sway), {0.0, 0.0, -1.2 * std::cos(8.0 * k * kDt)}, 0.15}};
    const ControlOutput out = controller.compute(state.q, state.dq, target, obstacles);
    failures += out.solved ? 0 : 1;
    slack = std::max(slack, out.obstacle_slack_norm);
    expectWithinEffort(controller.robot(), out);
    step(plant_, state, out.tau);
    ASSERT_TRUE(state.q.allFinite());
  }
  EXPECT_EQ(failures, 0);
  EXPECT_GT(slack, 0.1);  // the constraints did conflict
}

TEST_F(ControllerTest, SlacksVanishWithoutConflicts) {
  wbc::QpController controller(WBC_DEFAULT_URDF);
  const State state;
  const ControlOutput out = controller.compute(state.q, state.dq, reachableTarget());
  ASSERT_TRUE(out.solved);
  EXPECT_LT(out.joint_slack_norm, 1e-6);
  EXPECT_LT(out.obstacle_slack_norm, 1e-6);
  EXPECT_EQ(out.min_clearance, std::numeric_limits<double>::infinity());
}

TEST_F(ControllerTest, InvalidInputsGiveFiniteLimitedCommands) {
  wbc::QpController controller(WBC_DEFAULT_URDF);
  const double nan = std::numeric_limits<double>::quiet_NaN();
  State state;
  TaskTarget bad = reachableTarget();
  bad.pose.translation().x() = nan;

  const ControlOutput fallback = controller.compute(state.q, state.dq, bad);
  EXPECT_FALSE(fallback.solved);
  expectWithinEffort(controller.robot(), fallback);
  EXPECT_LT(fallback.ddq.norm(), 1e-9);

  state.q[0] = nan;
  const ControlOutput no_state = controller.compute(state.q, state.dq, reachableTarget());
  EXPECT_FALSE(no_state.solved);
  expectWithinEffort(controller.robot(), no_state);

  // The controller recovers on the next valid call.
  EXPECT_TRUE(controller.compute(kHome, JointVector::Zero(), reachableTarget()).solved);
}

TEST_F(ControllerTest, DlsConvergesInFreeSpace) {
  wbc::DlsController controller(WBC_DEFAULT_URDF);
  const TaskTarget target = reachableTarget();
  State state;
  for (int k = 0; k < 4000; ++k) {
    const ControlOutput out = controller.compute(state.q, state.dq, target);
    expectWithinEffort(controller.robot(), out);
    step(plant_, state, out.tau);
  }
  const wbc::Vector6 error = wbc::poseError(poseAt(plant_, state.q), target.pose);
  EXPECT_LT(error.head<3>().norm(), 0.005);
  EXPECT_LT(error.tail<3>().norm(), 0.01);
}

TEST_F(ControllerTest, DlsClipsTorquesToLimits) {
  wbc::DlsParams params;
  params.task = {1e5, 100.0, 1e5, 100.0, 5.0, 3.0};
  wbc::DlsController controller(WBC_DEFAULT_URDF, params);
  const State state;
  const ControlOutput out = controller.compute(state.q, state.dq, farTarget());
  expectWithinEffort(controller.robot(), out);
  const double peak = out.tau.cwiseAbs().cwiseQuotient(controller.robot().limits().effort).maxCoeff();
  EXPECT_DOUBLE_EQ(peak, 1.0);
}

}  // namespace
