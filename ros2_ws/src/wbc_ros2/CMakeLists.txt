cmake_minimum_required(VERSION 3.22)
project(wbc_ros2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The ament build tools need the system Python, not one from another environment.
if(NOT DEFINED Python3_EXECUTABLE AND EXISTS /usr/bin/python3)
  set(Python3_EXECUTABLE /usr/bin/python3)
endif()

# Let the installed node find the libraries it was linked with.
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# Core libraries from the repository root.
get_filename_component(WBC_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../.. REALPATH)
set(WBC_BUILD_APPS OFF)
add_subdirectory(${WBC_SOURCE_DIR} wbc_core EXCLUDE_FROM_ALL)

add_executable(wbc_controller_node src/wbc_controller_node.cpp)
target_link_libraries(wbc_controller_node PRIVATE
  wbc_controller
  wbc_robot_model
  rclcpp::rclcpp
  tf2_ros::tf2_ros
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${std_msgs_TARGETS}
  ${visualization_msgs_TARGETS})
target_compile_definitions(wbc_controller_node PRIVATE
  WBC_DEFAULT_URDF="${WBC_SOURCE_DIR}/models/mobile_manipulator.urdf")
target_compile_options(wbc_controller_node PRIVATE -Wall -Wextra -Wpedantic)

install(TARGETS wbc_controller_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
