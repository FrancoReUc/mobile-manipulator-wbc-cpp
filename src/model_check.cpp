// Evaluates the robot model for one state and prints the result as JSON.
//
// Usage: wbc_model_check [--urdf FILE] [STATE.json]
// The state {"q": [9 numbers], "dq": [9 numbers]} is read from stdin if no
// file is given.

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>

#include "wbc/robot_model.hpp"

namespace {

constexpr std::string_view kSpace = " \t\r\n";

/// Minimal reader for a flat array of numbers stored under "key".
wbc::JointVector parseVector(std::string_view text, std::string_view key) {
  const std::string quoted = std::format("\"{}\"", key);
  const auto fail = [&] {
    return std::runtime_error(std::format("expected {} with {} finite numbers", quoted, wbc::kDof));
  };

  std::size_t pos = text.find(quoted);
  if (pos == std::string_view::npos) {
    throw fail();
  }
  pos += quoted.size();
  const auto expect = [&](char symbol) {
    pos = text.find_first_not_of(kSpace, pos);
    if (pos == std::string_view::npos || text[pos] != symbol) {
      throw fail();
    }
    ++pos;
  };

  expect(':');
  expect('[');
  wbc::JointVector values;
  for (int i = 0; i < wbc::kDof; ++i) {
    pos = text.find_first_not_of(kSpace, pos);
    if (pos == std::string_view::npos) {
      throw fail();
    }
    const auto [end, error] =
        std::from_chars(text.data() + pos, text.data() + text.size(), values[i]);
    if (error != std::errc{} || !std::isfinite(values[i])) {
      throw fail();
    }
    pos = static_cast<std::size_t>(end - text.data());
    expect(i + 1 < wbc::kDof ? ',' : ']');
  }
  return values;
}

/// Writes a vector as a flat array and a matrix as an array of rows.
template <typename Derived>
std::string toJson(const Eigen::MatrixBase<Derived>& m) {
  std::string out = "[";
  if constexpr (Derived::ColsAtCompileTime == 1) {
    for (Eigen::Index i = 0; i < m.rows(); ++i) {
      out += std::format("{}{}", i > 0 ? "," : "", m(i));
    }
  } else {
    for (Eigen::Index i = 0; i < m.rows(); ++i) {
      out += std::format("{}{}", i > 0 ? "," : "", toJson(m.row(i).transpose()));
    }
  }
  return out + "]";
}

std::string report(const wbc::RobotModel& robot) {
  std::string out = "{\n";
  const auto field = [&out](std::string_view name, const std::string& value) {
    out += std::format("  \"{}\": {},\n", name, value);
  };
  field("ee_position", toJson(robot.eePose().translation()));
  field("ee_rotation", toJson(robot.eePose().rotation()));
  field("ee_jacobian", toJson(robot.eeJacobian()));
  field("ee_jacobian_dot_dq", toJson(robot.eeJacobianDotTimesVelocity()));
  field("mass_matrix", toJson(robot.massMatrix()));
  field("nonlinear_effects", toJson(robot.nonlinearEffects()));

  std::string spheres = "[";
  for (std::size_t i = 0; i < robot.collisionSpheres().size(); ++i) {
    const auto& sphere = robot.collisionSpheres()[i];
    spheres += std::format(
        "{}\n    {{\"name\": \"{}\", \"radius\": {}, \"position\": {}, \"jacobian\": {}}}",
        i > 0 ? "," : "", sphere.name, sphere.radius, toJson(robot.collisionPosition(i)),
        toJson(robot.collisionJacobian(i)));
  }
  field("collision_spheres", spheres + "\n  ]");

  const auto& limits = robot.limits();
  out += std::format(
      "  \"limits\": {{\"position_lower\": {}, \"position_upper\": {}, "
      "\"velocity\": {}, \"effort\": {}}}\n}}\n",
      toJson(limits.position_lower), toJson(limits.position_upper), toJson(limits.velocity),
      toJson(limits.effort));
  return out;
}

std::string readAll(std::istream& stream) {
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::filesystem::path urdf = WBC_DEFAULT_URDF;
    std::filesystem::path state_file;
    for (int i = 1; i < argc; ++i) {
      const std::string_view arg = argv[i];
      if (arg == "--urdf" && i + 1 < argc) {
        urdf = argv[++i];
      } else if (state_file.empty() && !arg.starts_with("--")) {
        state_file = arg;
      } else {
        throw std::runtime_error("usage: wbc_model_check [--urdf FILE] [STATE.json]");
      }
    }

    std::string text;
    if (state_file.empty()) {
      text = readAll(std::cin);
    } else {
      std::ifstream file(state_file);
      if (!file) {
        throw std::runtime_error("cannot open " + state_file.string());
      }
      text = readAll(file);
    }

    wbc::RobotModel robot(urdf);
    robot.update(parseVector(text, "q"), parseVector(text, "dq"));
    std::cout << report(robot);
    return EXIT_SUCCESS;
  } catch (const std::exception& error) {
    std::cerr << "wbc_model_check: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
