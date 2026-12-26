// ROS 2 front end of the whole-body controllers.
//
// A torque command is computed when a joint state arrives, once a target has
// been received. All poses and velocities are expressed in the world frame.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <pinocchio/spatial.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <visualization_msgs/msg/marker_array.hpp>

#include "wbc/dls_controller.hpp"
#include "wbc/qp_controller.hpp"

namespace {

using geometry_msgs::msg::PoseStamped;
using sensor_msgs::msg::JointState;
using std_msgs::msg::Float64MultiArray;
using visualization_msgs::msg::Marker;
using visualization_msgs::msg::MarkerArray;

constexpr auto kWorld = "world";
/// Target messages farther apart than this give no velocity estimate [s].
constexpr double kMaxFeedforwardGap = 0.05;

const std::array<std::string, wbc::kDof> kJointNames{
    "base_x",      "base_y",      "base_yaw",    "arm_joint_1", "arm_joint_2",
    "arm_joint_3", "arm_joint_4", "arm_joint_5", "arm_joint_6"};

using Controller = std::variant<wbc::QpController, wbc::DlsController>;
using Stamp = builtin_interfaces::msg::Time;

double seconds(const Stamp& stamp) { return rclcpp::Time(stamp).seconds(); }

geometry_msgs::msg::Point toPoint(const Eigen::Vector3d& v) {
  geometry_msgs::msg::Point p;
  p.x = v.x();
  p.y = v.y();
  p.z = v.z();
  return p;
}

geometry_msgs::msg::TransformStamped toTransform(const Stamp& stamp, const std::string& child,
                                                 const Eigen::Vector3d& position,
                                                 const Eigen::Quaterniond& rotation) {
  geometry_msgs::msg::TransformStamped t;
  t.header.stamp = stamp;
  t.header.frame_id = kWorld;
  t.child_frame_id = child;
  t.transform.translation.x = position.x();
  t.transform.translation.y = position.y();
  t.transform.translation.z = position.z();
  t.transform.rotation.x = rotation.x();
  t.transform.rotation.y = rotation.y();
  t.transform.rotation.z = rotation.z();
  t.transform.rotation.w = rotation.w();
  return t;
}

Marker sphereMarker(const Stamp& stamp, const std::string& ns, int id,
                    const Eigen::Vector3d& position, double radius,
                    const std::array<float, 4>& rgba) {
  Marker m;
  m.header.stamp = stamp;
  m.header.frame_id = kWorld;
  m.ns = ns;
  m.id = id;
  m.type = Marker::SPHERE;
  m.action = Marker::ADD;
  m.pose.position = toPoint(position);
  m.pose.orientation.w = 1.0;
  m.scale.x = m.scale.y = m.scale.z = 2.0 * radius;
  m.color.r = rgba[0];
  m.color.g = rgba[1];
  m.color.b = rgba[2];
  m.color.a = rgba[3];
  return m;
}

/// "vx vy vz", or empty for a static obstacle.
std::optional<Eigen::Vector3d> parseVelocity(const std::string& text) {
  if (text.find_first_not_of(" \t\r\n") == std::string::npos) {
    return Eigen::Vector3d::Zero();
  }
  std::istringstream stream(text);
  Eigen::Vector3d v;
  std::string rest;
  if (!(stream >> v.x() >> v.y() >> v.z()) || (stream >> rest) || !v.allFinite()) {
    return std::nullopt;
  }
  return v;
}

class WbcControllerNode : public rclcpp::Node {
 public:
  WbcControllerNode() : Node("wbc_controller_node") {
    const auto urdf = declare_parameter<std::string>("urdf_path", WBC_DEFAULT_URDF);
    const auto mode = declare_parameter<std::string>("controller_mode", "qp");
    const double rate = declare_parameter<double>("control_rate_hz", 500.0);
    const double viz_rate = declare_parameter<double>("viz_rate_hz", 50.0);
    sync_inputs_ = declare_parameter<bool>("sync_inputs", false);
    feedforward_ = declare_parameter<bool>("target_feedforward", true);

    if (!(rate > 0.0) || !(viz_rate >= 0.0)) {
      throw std::invalid_argument("control_rate_hz must be > 0 and viz_rate_hz >= 0");
    }
    viz_period_ = viz_rate > 0.0 ? 1.0 / viz_rate : -1.0;

    if (mode == "qp") {
      wbc::QpParams params;
      params.dt = 1.0 / rate;
      controller_ = std::make_unique<Controller>(std::in_place_type<wbc::QpController>, urdf,
                                                 params);
    } else if (mode == "dls") {
      controller_ = std::make_unique<Controller>(std::in_place_type<wbc::DlsController>, urdf);
    } else {
      throw std::invalid_argument("controller_mode must be 'qp' or 'dls', got '" + mode + "'");
    }

    torque_pub_ = create_publisher<Float64MultiArray>("/wbc/torque_cmd", 10);
    diagnostics_pub_ = create_publisher<Float64MultiArray>("/wbc/diagnostics", 10);
    marker_pub_ = create_publisher<MarkerArray>("/wbc/markers", 10);
    tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this);

    joint_sub_ = create_subscription<JointState>(
        "/joint_states", 10, [this](const JointState& msg) { onJointState(msg); });
    target_sub_ = create_subscription<PoseStamped>(
        "/wbc/target_pose", 10, [this](const PoseStamped& msg) { onTarget(msg); });
    obstacle_sub_ = create_subscription<MarkerArray>(
        "/wbc/obstacles", 10, [this](const MarkerArray& msg) { onObstacles(msg); });

    RCLCPP_INFO(get_logger(), "controller '%s' ready at %.0f Hz", mode.c_str(), rate);
  }

 private:
  struct State {
    Stamp stamp;
    wbc::JointVector q;
    wbc::JointVector dq;
  };

  void onJointState(const JointState& msg) {
    State state;
    state.stamp = msg.header.stamp;
    for (int i = 0; i < wbc::kDof; ++i) {
      const auto it = std::find(msg.name.begin(), msg.name.end(), kJointNames[i]);
      const auto j = static_cast<std::size_t>(it - msg.name.begin());
      if (it == msg.name.end() || j >= msg.position.size() || j >= msg.velocity.size()) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000,
                             "joint state without position and velocity of '%s'",
                             kJointNames[i].c_str());
        return;
      }
      state.q[i] = msg.position[j];
      state.dq[i] = msg.velocity[j];
    }
    if (!state.q.allFinite() || !state.dq.allFinite()) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "non-finite joint state ignored");
      return;
    }
    pending_ = state;
    step();
  }

  void onTarget(const PoseStamped& msg) {
    const auto& p = msg.pose.position;
    const auto& o = msg.pose.orientation;
    const Eigen::Vector3d position(p.x, p.y, p.z);
    const Eigen::Quaterniond quat(o.w, o.x, o.y, o.z);
    if (!position.allFinite() || !std::isfinite(quat.norm()) || quat.norm() < 1e-9) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "invalid target pose ignored");
      return;
    }

    wbc::TaskTarget target;
    target.pose = pinocchio::SE3(quat.normalized().toRotationMatrix(), position);

    // PoseStamped has no twist: estimate feedforward terms by backward
    // differences of consecutive targets.
    const double dt = target_ ? seconds(msg.header.stamp) - seconds(target_stamp_) : 0.0;
    if (feedforward_ && dt > 0.0 && dt <= kMaxFeedforwardGap) {
      target.twist.head<3>() = (position - target_->pose.translation()) / dt;
      const Eigen::Matrix3d delta = target.pose.rotation() * target_->pose.rotation().transpose();
      target.twist.tail<3>() = pinocchio::log3(delta) / dt;
      target.acceleration = (target.twist - target_->twist) / dt;
    }
    target_ = target;
    target_stamp_ = msg.header.stamp;
    step();
  }

  void onObstacles(const MarkerArray& msg) {
    for (const Marker& m : msg.markers) {
      obstacle_stamp_ = m.header.stamp;
      const auto key = std::make_pair(m.ns, m.id);
      if (m.action == Marker::DELETEALL) {
        obstacles_.clear();
      } else if (m.action == Marker::DELETE) {
        obstacles_.erase(key);
      } else if (m.type == Marker::SPHERE) {
        const Eigen::Vector3d position(m.pose.position.x, m.pose.position.y, m.pose.position.z);
        const double radius = 0.5 * m.scale.x;
        const auto velocity = parseVelocity(m.text);
        if (!position.allFinite() || !std::isfinite(radius) || radius < 0.0 || !velocity) {
          RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "invalid obstacle ignored");
          continue;
        }
        obstacles_[key] = {position, *velocity, radius};
      }
    }
    step();
  }

  /// Computes a command if there is a new state and its inputs are complete.
  void step() {
    if (!pending_ || !target_) {
      return;
    }
    // Messages on different topics can arrive in any order. With sync_inputs
    // the command waits for the target and obstacles stamped like the state.
    if (sync_inputs_ &&
        (target_stamp_ != pending_->stamp || obstacle_stamp_ != pending_->stamp)) {
      return;
    }
    const State state = *pending_;
    pending_.reset();

    std::vector<wbc::Obstacle> obstacles;
    obstacles.reserve(obstacles_.size());
    for (const auto& entry : obstacles_) {
      obstacles.push_back(entry.second);
    }

    std::visit(
        [&](auto& controller) {
          const wbc::ControlOutput out =
              controller.compute(state.q, state.dq, *target_, obstacles);
          publishCommand(state, out, controller.robot());
          publishVisualization(state, controller.robot(), obstacles);
        },
        *controller_);
  }

  void publishCommand(const State& state, const wbc::ControlOutput& out,
                      const wbc::RobotModel& robot) {
    const double error =
        (target_->pose.translation() - robot.eePose().translation()).norm();
    Float64MultiArray diagnostics;
    diagnostics.data = {out.solve_time_us, out.min_clearance, error, out.solved ? 1.0 : 0.0,
                        seconds(state.stamp)};
    diagnostics_pub_->publish(diagnostics);

    Float64MultiArray torque;
    torque.data.assign(out.tau.data(), out.tau.data() + wbc::kDof);
    torque_pub_->publish(torque);
  }

  /// TF and markers, throttled to viz_rate_hz of state time.
  void publishVisualization(const State& state, const wbc::RobotModel& robot,
                            const std::vector<wbc::Obstacle>& obstacles) {
    const double now = seconds(state.stamp);
    if (viz_period_ < 0.0 ||
        (last_viz_ && now >= *last_viz_ && now - *last_viz_ < viz_period_ - 1e-6)) {
      return;
    }
    last_viz_ = now;

    const Eigen::Vector3d base(state.q[0], state.q[1], 0.0);
    const Eigen::Quaterniond yaw(Eigen::AngleAxisd(state.q[2], Eigen::Vector3d::UnitZ()));
    const Eigen::Vector3d ee = robot.eePose().translation();
    const Eigen::Vector3d goal = target_->pose.translation();
    tf_broadcaster_->sendTransform(std::vector<geometry_msgs::msg::TransformStamped>{
        toTransform(state.stamp, "base_link", base, yaw),
        toTransform(state.stamp, "ee_link", ee,
                    Eigen::Quaterniond(robot.eePose().rotation())),
        toTransform(state.stamp, "target", goal,
                    Eigen::Quaterniond(target_->pose.rotation()))});

    MarkerArray markers;
    Marker clear;
    clear.header.stamp = state.stamp;
    clear.header.frame_id = kWorld;
    clear.action = Marker::DELETEALL;
    markers.markers.push_back(clear);
    markers.markers.push_back(
        sphereMarker(state.stamp, "target", 0, goal, 0.035, {0.0F, 0.62F, 0.45F, 1.0F}));
    markers.markers.push_back(
        sphereMarker(state.stamp, "end_effector", 0, ee, 0.03, {0.9F, 0.62F, 0.0F, 1.0F}));
    const auto& spheres = robot.collisionSpheres();
    for (std::size_t i = 0; i < spheres.size(); ++i) {
      markers.markers.push_back(sphereMarker(state.stamp, "robot", static_cast<int>(i),
                                             robot.collisionPosition(i), spheres[i].radius,
                                             {0.0F, 0.45F, 0.7F, 0.35F}));
    }
    for (std::size_t i = 0; i < obstacles.size(); ++i) {
      markers.markers.push_back(sphereMarker(state.stamp, "obstacles", static_cast<int>(i),
                                             obstacles[i].position, obstacles[i].radius,
                                             {0.84F, 0.37F, 0.0F, 0.8F}));
    }
    marker_pub_->publish(markers);
  }

  std::unique_ptr<Controller> controller_;
  bool sync_inputs_{false};
  bool feedforward_{true};
  double viz_period_{0.02};

  std::optional<State> pending_;
  std::optional<wbc::TaskTarget> target_;
  Stamp target_stamp_;
  Stamp obstacle_stamp_;
  std::map<std::pair<std::string, int>, wbc::Obstacle> obstacles_;
  std::optional<double> last_viz_;

  rclcpp::Publisher<Float64MultiArray>::SharedPtr torque_pub_;
  rclcpp::Publisher<Float64MultiArray>::SharedPtr diagnostics_pub_;
  rclcpp::Publisher<MarkerArray>::SharedPtr marker_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;
  rclcpp::Subscription<JointState>::SharedPtr joint_sub_;
  rclcpp::Subscription<PoseStamped>::SharedPtr target_sub_;
  rclcpp::Subscription<MarkerArray>::SharedPtr obstacle_sub_;
};

}  // namespace

int main(int argc, char** argv) {
  // Pinocchio's URDF parser and Fast DDS are built against different tinyxml2
  // major versions that export the same symbols, and the process crashes if
  // Fast DDS parses XML. Skip its optional default profile file.
  setenv("SKIP_DEFAULT_XML_FILE", "1", 0);
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    rclcpp::spin(std::make_shared<WbcControllerNode>());
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("wbc_controller_node"), "%s", e.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
