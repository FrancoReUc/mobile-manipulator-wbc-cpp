# Usage: source scripts/env.sh
# Sets up the isolated conda-forge environment (Pinocchio, Eigen, ProxSuite, OSQP,
# GTest), MuJoCo offscreen rendering, and ROS 2 Jazzy.

WBC_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export WBC_ROOT
WBC_PREFIX="${WBC_PREFIX:-$HOME/miniforge3/envs/wbc_cpp_ros2}"
export WBC_PREFIX
export WBC_PYTHON="$WBC_PREFIX/bin/python"

export MUJOCO_GL=egl
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="$WBC_ROOT/.cache/matplotlib"
# ROS 2 logs go into the project.
export ROS_LOG_DIR="$WBC_ROOT/.cache/ros_log"
mkdir -p "$MPLCONFIGDIR" "$ROS_LOG_DIR"

# Build tools from the environment (CMake, Ninja, CTest) come first on PATH.
case ":$PATH:" in
  *":$WBC_PREFIX/bin:"*) ;;
  *) export PATH="$WBC_PREFIX/bin:$PATH" ;;
esac

# Compiler: the system Ubuntu 24.04 g++ 13.3 is used on purpose. It is the same
# compiler ROS 2 Jazzy binaries are built with, so objects link cleanly against
# librclcpp. The conda-forge libraries only need GLIBCXX <= 3.4.29.
export CC=/usr/bin/gcc
export CXX=/usr/bin/g++

# CMake finds Pinocchio, ProxSuite, OSQP, Eigen and GTest in the environment.
case ":${CMAKE_PREFIX_PATH:-}:" in
  *":$WBC_PREFIX:"*) ;;
  *) export CMAKE_PREFIX_PATH="$WBC_PREFIX${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" ;;
esac

# libstdc++ note: the environment ships a newer libstdc++ (GLIBCXX_3.4.36) than
# the system one (GLIBCXX_3.4.33). Putting the environment lib directory on
# LD_LIBRARY_PATH makes every binary use the newer, backward compatible
# libstdc++, which works for both the conda-forge libraries and ROS 2 Jazzy.
# CMake also records the environment lib directory in the binaries' RUNPATH.
case ":${LD_LIBRARY_PATH:-}:" in
  *":$WBC_PREFIX/lib:"*) ;;
  *) export LD_LIBRARY_PATH="$WBC_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
esac

# ROS 2 Jazzy.
if [ -f /opt/ros/jazzy/setup.bash ]; then
  # shellcheck disable=SC1091
  source /opt/ros/jazzy/setup.bash
fi
