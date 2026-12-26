#include "wbc/robot_model.hpp"

#include <stdexcept>

#include <coal/shape/geometric_shapes.h>
#include <pinocchio/algorithm/crba.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/rnea.hpp>
#include <pinocchio/geometry.hpp>
#include <pinocchio/parsers/urdf.hpp>

namespace wbc {
namespace {

pinocchio::Model loadModel(const std::filesystem::path& urdf_path) {
  pinocchio::Model model;
  pinocchio::urdf::buildModel(urdf_path.string(), model);
  if (model.nq != kDof || model.nv != kDof) {
    throw std::runtime_error("expected a 9-DoF model in " + urdf_path.string());
  }
  return model;
}

std::vector<CollisionSphere> loadSpheres(const pinocchio::Model& model,
                                         const std::filesystem::path& urdf_path) {
  pinocchio::GeometryModel geometry;
  pinocchio::urdf::buildGeom(model, urdf_path.string(), pinocchio::COLLISION, geometry);

  std::vector<CollisionSphere> spheres;
  spheres.reserve(geometry.geometryObjects.size());
  for (const auto& object : geometry.geometryObjects) {
    const auto* sphere = dynamic_cast<const coal::Sphere*>(object.geometry.get());
    if (sphere == nullptr) {
      throw std::runtime_error("collision geometry is not a sphere: " + object.name);
    }
    spheres.push_back({object.name, sphere->radius, object.parentJoint, object.placement});
  }
  return spheres;
}

}  // namespace

RobotModel::RobotModel(const std::filesystem::path& urdf_path, const std::string& ee_frame)
    : model_(loadModel(urdf_path)),
      data_(model_),
      spheres_(loadSpheres(model_, urdf_path)),
      sphere_positions_(spheres_.size(), Eigen::Vector3d::Zero()),
      sphere_jacobians_(spheres_.size(), PointJacobian::Zero()),
      sphere_bias_accels_(spheres_.size(), Eigen::Vector3d::Zero()) {
  if (!model_.existFrame(ee_frame)) {
    throw std::runtime_error("end-effector frame not found: " + ee_frame);
  }
  ee_frame_id_ = model_.getFrameId(ee_frame);
  limits_ = {model_.lowerPositionLimit, model_.upperPositionLimit, model_.upperVelocityLimit,
             model_.upperEffortLimit};
}

void RobotModel::update(const JointVector& q, const JointVector& dq) {
  constexpr auto kFrame = pinocchio::LOCAL_WORLD_ALIGNED;

  // crba only guarantees the upper triangle.
  pinocchio::crba(model_, data_, q);
  mass_matrix_ = data_.M.selfadjointView<Eigen::Upper>();
  bias_ = pinocchio::nonLinearEffects(model_, data_, q, dq);

  pinocchio::computeJointJacobians(model_, data_, q);
  // Zero joint acceleration, so frame accelerations equal dJ * dq.
  pinocchio::forwardKinematics(model_, data_, q, dq, JointVector::Zero());
  pinocchio::updateFramePlacements(model_, data_);

  ee_pose_ = data_.oMf[ee_frame_id_];
  ee_jacobian_.setZero();
  pinocchio::getFrameJacobian(model_, data_, ee_frame_id_, kFrame, ee_jacobian_);
  ee_bias_accel_ =
      pinocchio::getFrameClassicalAcceleration(model_, data_, ee_frame_id_, kFrame).toVector();

  FrameJacobian jacobian;
  for (std::size_t i = 0; i < spheres_.size(); ++i) {
    const CollisionSphere& sphere = spheres_[i];
    sphere_positions_[i] = data_.oMi[sphere.joint].act(sphere.placement.translation());
    jacobian.setZero();
    pinocchio::getFrameJacobian(model_, data_, sphere.joint, sphere.placement, kFrame, jacobian);
    sphere_jacobians_[i] = jacobian.topRows<3>();
    sphere_bias_accels_[i] = pinocchio::getFrameClassicalAcceleration(model_, data_, sphere.joint,
                                                                      sphere.placement, kFrame)
                                 .linear();
  }
}

JointVector RobotModel::gravity(const JointVector& q) {
  return pinocchio::computeGeneralizedGravity(model_, data_, q);
}

}  // namespace wbc
