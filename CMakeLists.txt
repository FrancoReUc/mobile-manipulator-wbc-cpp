cmake_minimum_required(VERSION 3.22)
project(mobile_manipulator_wbc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Use the Boost CMake package files when Pinocchio looks up Boost.
if(POLICY CMP0167)
  set(CMAKE_POLICY_DEFAULT_CMP0167 NEW)
endif()

# OFF builds the two libraries only, for projects that add this directory.
option(WBC_BUILD_APPS "Build the C interface, tools and tests" ON)

find_package(pinocchio REQUIRED)
find_package(proxsuite CONFIG REQUIRED)

add_library(wbc_robot_model src/robot_model.cpp)
target_include_directories(wbc_robot_model PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(wbc_robot_model PUBLIC
  pinocchio::pinocchio_default
  pinocchio::pinocchio_parsers
  coal::coal)
target_compile_options(wbc_robot_model PRIVATE -Wall -Wextra -Wpedantic)
# GCC 13 reports a false positive inside Pinocchio's CRBA joint visitors.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(wbc_robot_model PRIVATE -Wno-aggressive-loop-optimizations)
endif()

set(WBC_DEFAULT_URDF ${CMAKE_CURRENT_SOURCE_DIR}/models/mobile_manipulator.urdf)

add_library(wbc_controller
  src/control_common.cpp
  src/qp_controller.cpp
  src/dls_controller.cpp)
target_link_libraries(wbc_controller
  PUBLIC wbc_robot_model
  PRIVATE proxsuite::proxsuite)
target_compile_options(wbc_controller PRIVATE -Wall -Wextra -Wpedantic)

set_target_properties(wbc_robot_model wbc_controller PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(NOT WBC_BUILD_APPS)
  return()
endif()

# C interface for other languages. Only the wbc_* functions are exported.
add_library(wbc_c_api SHARED src/c_api.cpp)
target_include_directories(wbc_c_api PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(wbc_c_api PRIVATE wbc_controller)
target_compile_options(wbc_c_api PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(wbc_c_api PRIVATE
  LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/src/c_api.map)
set_target_properties(wbc_c_api PROPERTIES
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/c_api.map)

add_executable(wbc_bench src/wbc_bench.cpp)
target_link_libraries(wbc_bench PRIVATE wbc_controller)
target_compile_definitions(wbc_bench PRIVATE
  WBC_DEFAULT_URDF="${WBC_DEFAULT_URDF}"
  WBC_OUTPUT_DIR="${CMAKE_CURRENT_SOURCE_DIR}/outputs"
  WBC_BUILD_TYPE="$<CONFIG>")
target_compile_options(wbc_bench PRIVATE -Wall -Wextra -Wpedantic)

add_executable(wbc_model_check src/model_check.cpp)
target_link_libraries(wbc_model_check PRIVATE wbc_robot_model)
target_compile_definitions(wbc_model_check PRIVATE WBC_DEFAULT_URDF="${WBC_DEFAULT_URDF}")
target_compile_options(wbc_model_check PRIVATE -Wall -Wextra -Wpedantic)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  include(GoogleTest)
  add_executable(test_robot_model tests/cpp/test_robot_model.cpp)
  target_link_libraries(test_robot_model PRIVATE wbc_robot_model GTest::gtest_main)
  target_compile_definitions(test_robot_model PRIVATE WBC_DEFAULT_URDF="${WBC_DEFAULT_URDF}")
  target_compile_options(test_robot_model PRIVATE -Wall -Wextra)
  gtest_discover_tests(test_robot_model)

  add_executable(test_controllers tests/cpp/test_controllers.cpp)
  target_link_libraries(test_controllers PRIVATE wbc_controller GTest::gtest_main)
  target_compile_definitions(test_controllers PRIVATE WBC_DEFAULT_URDF="${WBC_DEFAULT_URDF}")
  target_compile_options(test_controllers PRIVATE -Wall -Wextra)
  gtest_discover_tests(test_controllers)

  add_executable(test_c_api tests/cpp/test_c_api.cpp)
  target_link_libraries(test_c_api PRIVATE wbc_c_api wbc_controller GTest::gtest_main)
  target_compile_definitions(test_c_api PRIVATE WBC_DEFAULT_URDF="${WBC_DEFAULT_URDF}")
  target_compile_options(test_c_api PRIVATE -Wall -Wextra)
  gtest_discover_tests(test_c_api)
endif()
