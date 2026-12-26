#include <limits>
#include <memory>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "wbc/c_api.h"
#include "wbc/dls_controller.hpp"
#include "wbc/qp_controller.hpp"

namespace {

using wbc::JointVector;

const JointVector kQ = wbc::PostureGains{}.nominal;
const JointVector kDq = JointVector::Constant(0.1);
const double kPosition[3] = {0.9, 0.2, 0.9};
const double kQuat[4] = {0.5, 0.5, 0.5, 0.5};
const double kTwist[6] = {0.1, -0.2, 0.0, 0.0, 0.0, 0.3};
const double kObstacle[7] = {1.2, 0.0, 0.8, -0.3, 0.0, 0.0, 0.1};

wbc::TaskTarget cppTarget() {
  const Eigen::Quaterniond quat(kQuat[0], kQuat[1], kQuat[2], kQuat[3]);
  wbc::TaskTarget target{pinocchio::SE3(quat.toRotationMatrix(),
                                        Eigen::Map<const Eigen::Vector3d>(kPosition))};
  target.twist = Eigen::Map<const wbc::Vector6>(kTwist);
  return target;
}

const std::vector<wbc::Obstacle> kCppObstacles{{{1.2, 0.0, 0.8}, {-0.3, 0.0, 0.0}, 0.1}};

struct Output {
  JointVector tau{JointVector::Constant(1.0)};
  JointVector ddq{JointVector::Constant(1.0)};
  double time_us{-1.0};
  double clearance{-1.0};
  int solved{-1};
};

template <typename Function>
int call(Function compute, void* handle, Output& out, const double* q = kQ.data(),
         const double* quat = kQuat, const double* obstacles = kObstacle, int count = 1) {
  return compute(handle, q, kDq.data(), kPosition, quat, kTwist, nullptr, obstacles, count,
                 out.tau.data(), out.ddq.data(), &out.time_us, &out.clearance, &out.solved);
}

using Handle = std::unique_ptr<void, void (*)(void*)>;
Handle makeQp() { return {wbc_qp_create(WBC_DEFAULT_URDF), wbc_qp_destroy}; }
Handle makeDls() { return {wbc_dls_create(WBC_DEFAULT_URDF), wbc_dls_destroy}; }

TEST(CApiTest, MatchesCppControllers) {
  const Handle qp = makeQp();
  const Handle dls = makeDls();
  ASSERT_NE(qp, nullptr);
  ASSERT_NE(dls, nullptr);
  wbc::QpController qp_cpp(WBC_DEFAULT_URDF);
  wbc::DlsController dls_cpp(WBC_DEFAULT_URDF);

  Output out;
  ASSERT_EQ(call(wbc_qp_compute, qp.get(), out), WBC_OK);
  const wbc::ControlOutput expected = qp_cpp.compute(kQ, kDq, cppTarget(), kCppObstacles);
  EXPECT_EQ(out.solved, 1);
  EXPECT_LT((out.tau - expected.tau).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_LT((out.ddq - expected.ddq).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_NEAR(out.clearance, expected.min_clearance, 1e-12);
  EXPECT_GT(out.time_us, 0.0);

  ASSERT_EQ(call(wbc_dls_compute, dls.get(), out), WBC_OK);
  const wbc::ControlOutput baseline = dls_cpp.compute(kQ, kDq, cppTarget(), kCppObstacles);
  EXPECT_LT((out.tau - baseline.tau).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_GT(out.time_us, 0.0);
}

TEST(CApiTest, RejectsBadInput) {
  const Handle qp = makeQp();
  Output out;
  EXPECT_EQ(call(wbc_qp_compute, nullptr, out), WBC_ERROR_NULL);
  EXPECT_EQ(call(wbc_qp_compute, qp.get(), out, nullptr), WBC_ERROR_NULL);
  EXPECT_EQ(call(wbc_qp_compute, qp.get(), out, kQ.data(), kQuat, nullptr, 1), WBC_ERROR_NULL);
  EXPECT_EQ(call(wbc_qp_compute, qp.get(), out, kQ.data(), kQuat, kObstacle, -1),
            WBC_ERROR_ARGUMENT);

  JointVector q = kQ;
  q[0] = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(call(wbc_qp_compute, qp.get(), out, q.data()), WBC_ERROR_NOT_FINITE);
  EXPECT_EQ(out.solved, 0);
  EXPECT_TRUE(out.tau.isZero());

  const double zero_quat[4] = {0, 0, 0, 0};
  EXPECT_EQ(call(wbc_qp_compute, qp.get(), out, kQ.data(), zero_quat), WBC_ERROR_ARGUMENT);

  EXPECT_EQ(wbc_qp_create(nullptr), nullptr);
  EXPECT_EQ(wbc_qp_create("does_not_exist.urdf"), nullptr);
  EXPECT_EQ(wbc_dls_create("does_not_exist.urdf"), nullptr);
  EXPECT_EQ(wbc_qp_create_with_period(WBC_DEFAULT_URDF, 0.0), nullptr);
  wbc_qp_reset(nullptr);
  wbc_qp_destroy(nullptr);
  wbc_dls_destroy(nullptr);
}

}  // namespace
