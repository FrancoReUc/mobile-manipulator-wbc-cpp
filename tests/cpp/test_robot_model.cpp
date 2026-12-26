#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>
#include <gtest/gtest.h>
#include <pinocchio/parsers/urdf.hpp>

#include "wbc/robot_model.hpp"

namespace {

using wbc::JointVector;

constexpr int kSamples = 20;
constexpr double kStep = 1e-6;  // central finite difference step

class RobotModelTest : public ::testing::Test {
 protected:
  /// Uniform random vector inside [-bound, bound].
  JointVector randomWithin(const JointVector& bound) {
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    return bound.cwiseProduct(JointVector::NullaryExpr([&] { return unit(rng_); }));
  }
  JointVector randomPosition() {
    JointVector bound = robot_.limits().position_upper;
    bound.head<3>() << 2.0, 2.0, 3.14;
    return randomWithin(bound);
  }
  JointVector randomVelocity() { return randomWithin(robot_.limits().velocity); }

  wbc::RobotModel robot_{WBC_DEFAULT_URDF};
  std::mt19937 rng_{42};
};

/// World-aligned rotation vector taking rotation a to rotation b.
Eigen::Vector3d rotationDifference(const Eigen::Matrix3d& a, const Eigen::Matrix3d& b) {
  const Eigen::AngleAxisd delta(b * a.transpose());
  return delta.angle() * delta.axis();
}

TEST_F(RobotModelTest, LoadsNineDofModel) {
  pinocchio::Model model;
  pinocchio::urdf::buildModel(WBC_DEFAULT_URDF, model);
  EXPECT_EQ(model.nq, wbc::kDof);
  EXPECT_EQ(model.nv, wbc::kDof);
  EXPECT_FALSE(robot_.collisionSpheres().empty());
  EXPECT_THROW(wbc::RobotModel("does_not_exist.urdf"), std::exception);
  EXPECT_THROW(wbc::RobotModel(WBC_DEFAULT_URDF, "no_such_frame"), std::runtime_error);
}

TEST_F(RobotModelTest, EndEffectorJacobianMatchesFiniteDifferences) {
  double max_error = 0.0;
  for (int sample = 0; sample < kSamples; ++sample) {
    const JointVector q = randomPosition();
    robot_.update(q, JointVector::Zero());
    const wbc::FrameJacobian analytical = robot_.eeJacobian();

    wbc::FrameJacobian numerical;
    for (int j = 0; j < wbc::kDof; ++j) {
      robot_.update(q + kStep * JointVector::Unit(j), JointVector::Zero());
      const pinocchio::SE3 plus = robot_.eePose();
      robot_.update(q - kStep * JointVector::Unit(j), JointVector::Zero());
      const pinocchio::SE3 minus = robot_.eePose();
      numerical.col(j).head<3>() = (plus.translation() - minus.translation()) / (2 * kStep);
      numerical.col(j).tail<3>() =
          rotationDifference(minus.rotation(), plus.rotation()) / (2 * kStep);
    }
    max_error = std::max(max_error, (analytical - numerical).cwiseAbs().maxCoeff());
  }
  EXPECT_LT(max_error, 1e-6);
}

TEST_F(RobotModelTest, JacobianDerivativeTermMatchesFiniteDifferences) {
  double max_error = 0.0;
  for (int sample = 0; sample < kSamples; ++sample) {
    const JointVector q = randomPosition();
    const JointVector dq = randomVelocity();
    robot_.update(q + kStep * dq, dq);
    const wbc::Vector6 plus = robot_.eeJacobian() * dq;
    robot_.update(q - kStep * dq, dq);
    const wbc::Vector6 minus = robot_.eeJacobian() * dq;
    robot_.update(q, dq);
    const wbc::Vector6 numerical = (plus - minus) / (2 * kStep);
    max_error = std::max(
        max_error, (robot_.eeJacobianDotTimesVelocity() - numerical).cwiseAbs().maxCoeff());
  }
  EXPECT_LT(max_error, 1e-6);
}

TEST_F(RobotModelTest, MassMatrixIsSymmetricPositiveDefinite) {
  for (int sample = 0; sample < kSamples; ++sample) {
    robot_.update(randomPosition(), randomVelocity());
    const wbc::JointMatrix& mass = robot_.massMatrix();
    EXPECT_LT((mass - mass.transpose()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_EQ(Eigen::LLT<wbc::JointMatrix>(mass).info(), Eigen::Success);
  }
}

TEST_F(RobotModelTest, BiasAtRestEqualsGravity) {
  for (int sample = 0; sample < kSamples; ++sample) {
    const JointVector q = randomPosition();
    robot_.update(q, JointVector::Zero());
    const JointVector bias = robot_.nonlinearEffects();
    EXPECT_LT((bias - robot_.gravity(q)).cwiseAbs().maxCoeff(), 1e-10);
    // Gravity does no work on the planar base joints.
    EXPECT_LT(bias.head<3>().cwiseAbs().maxCoeff(), 1e-10);
  }
}

TEST_F(RobotModelTest, CollisionJacobiansMatchFiniteDifferences) {
  const std::size_t count = robot_.collisionSpheres().size();
  double max_error = 0.0;
  for (int sample = 0; sample < kSamples; ++sample) {
    const JointVector q = randomPosition();
    robot_.update(q, JointVector::Zero());
    std::vector<wbc::PointJacobian> analytical;
    for (std::size_t i = 0; i < count; ++i) {
      analytical.push_back(robot_.collisionJacobian(i));
    }

    for (int j = 0; j < wbc::kDof; ++j) {
      robot_.update(q + kStep * JointVector::Unit(j), JointVector::Zero());
      std::vector<Eigen::Vector3d> plus;
      for (std::size_t i = 0; i < count; ++i) {
        plus.push_back(robot_.collisionPosition(i));
      }
      robot_.update(q - kStep * JointVector::Unit(j), JointVector::Zero());
      for (std::size_t i = 0; i < count; ++i) {
        const Eigen::Vector3d numerical = (plus[i] - robot_.collisionPosition(i)) / (2 * kStep);
        max_error =
            std::max(max_error, (analytical[i].col(j) - numerical).cwiseAbs().maxCoeff());
      }
    }
  }
  EXPECT_LT(max_error, 1e-6);
}

TEST_F(RobotModelTest, CollisionBiasAccelerationsMatchFiniteDifferences) {
  const std::size_t count = robot_.collisionSpheres().size();
  double max_error = 0.0;
  for (int sample = 0; sample < kSamples; ++sample) {
    const JointVector q = randomPosition();
    const JointVector dq = randomVelocity();
    std::vector<Eigen::Vector3d> plus;
    robot_.update(q + kStep * dq, dq);
    for (std::size_t i = 0; i < count; ++i) {
      plus.push_back(robot_.collisionJacobian(i) * dq);
    }
    std::vector<Eigen::Vector3d> minus;
    robot_.update(q - kStep * dq, dq);
    for (std::size_t i = 0; i < count; ++i) {
      minus.push_back(robot_.collisionJacobian(i) * dq);
    }
    robot_.update(q, dq);
    for (std::size_t i = 0; i < count; ++i) {
      const Eigen::Vector3d numerical = (plus[i] - minus[i]) / (2 * kStep);
      max_error = std::max(
          max_error, (robot_.collisionBiasAcceleration(i) - numerical).cwiseAbs().maxCoeff());
    }
  }
  EXPECT_LT(max_error, 1e-6);
}

TEST_F(RobotModelTest, LimitsAreLoadedAndConsistent) {
  const wbc::JointLimits& limits = robot_.limits();
  EXPECT_TRUE((limits.position_lower.array() < limits.position_upper.array()).all());
  EXPECT_TRUE((limits.velocity.array() > 0.0).all());
  EXPECT_TRUE((limits.effort.array() > 0.0).all());
  EXPECT_TRUE(limits.position_upper.allFinite());
  EXPECT_DOUBLE_EQ(limits.effort[0], 400.0);
  EXPECT_DOUBLE_EQ(limits.velocity[8], 3.14);
}

TEST_F(RobotModelTest, EffortLimitsCoverGravityTorques) {
  for (int sample = 0; sample < 1000; ++sample) {
    const JointVector g = robot_.gravity(randomPosition());
    EXPECT_TRUE((g.cwiseAbs().array() < robot_.limits().effort.array()).all());
  }
}

}  // namespace
