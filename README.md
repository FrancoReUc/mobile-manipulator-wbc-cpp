# Mobile manipulator whole-body control

Whole-body torque control of a 9-DoF holonomic mobile manipulator: a QP
controller with obstacle avoidance in C++20 (Pinocchio, ProxQP), a damped least
squares baseline, closed-loop MuJoCo benchmarks and a ROS 2 Jazzy node.

![Side by side in scenario B: QP-WBC and the DLS baseline with a crane payload, a walking operator and a lift AGV](outputs/wbc_demo.gif)

Scenario B, QP-WBC (left) and the DLS baseline (right), synchronized. The moving
obstacles are drawn as a crane payload, an operator carrying a toolbox and a lift
AGV; the wire shells are the spheres the controllers are given: one for the
payload, one for the AGV and a cluster of seven that covers the whole body of the
operator. The RGB frame and the dashed line are the target and its path.

QP-WBC temporarily yields end-effector tracking while dodging obstacles to keep
positive clearance, whereas the DLS baseline keeps its tracking error low by
colliding straight through them.

| Stage | Content | Verified by |
|-------|---------|-------------|
| 1. Model | URDF and MJCF, kinematics and dynamics library | parity tests against MuJoCo |
| 2. Control | QP whole-body controller and DLS baseline | GoogleTest, solve time benchmark |
| 3. Benchmark | C interface, four MuJoCo scenarios | `outputs/phase3_benchmark.json` |
| 4. ROS 2 | C++ controller node, MuJoCo bridge, launch file | `outputs/phase4_ros2_e2e.json` |

## Repository structure

```
include/wbc/   public headers (C++ and C)
src/           libraries, C interface, benchmark and model check tools
models/        generated URDF and MJCF
scripts/       environment, model generation, simulation, bridge, plots
ros2_ws/src/   ROS 2 package wbc_ros2 (node and launch file)
tests/         GoogleTest (tests/cpp) and pytest
outputs/       recorded results and figures
```

## Quickstart

`scripts/env.sh` selects a conda-forge environment (default
`~/miniforge3/envs/wbc_cpp_ros2`, override with `WBC_PREFIX`) with Pinocchio 4,
ProxSuite, Eigen, GTest, CMake, Ninja and Python with NumPy, SciPy, Matplotlib,
Pillow, pytest and MuJoCo. The compiler is the system g++ 13. The ROS 2 part
also needs ROS 2 Jazzy in `/opt/ros/jazzy` and colcon. Run all commands from the
repository root in a shell where the environment is sourced.

```bash
source scripts/env.sh

# Build
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Test
ctest --test-dir build --output-on-failure   # 21 C++ tests
$WBC_PYTHON -m pytest -q                     # 23 Python tests

# Solve time benchmark
./build/wbc_bench                            # outputs/phase2_bench.json
$WBC_PYTHON scripts/plot_latency.py          # outputs/qp_latency_bench.png

# Closed-loop benchmark
$WBC_PYTHON scripts/run_benchmark.py         # outputs/phase3_benchmark.json
$WBC_PYTHON scripts/plot_ablation.py         # outputs/wbc_ablation_plots.png
$WBC_PYTHON scripts/render_demo.py           # outputs/wbc_demo.gif

# ROS 2 Jazzy: build and run the live demo
(cd ros2_ws && colcon build --symlink-install)
source ros2_ws/install/setup.bash
ros2 launch wbc_ros2 wbc_demo.launch.py      # outputs/phase4_ros2_e2e.json
$WBC_PYTHON scripts/plot_ros2_e2e.py         # outputs/ros2_e2e_preview.png
```

One of the Python tests runs a short ROS 2 demo. It is skipped until the ROS 2
workspace has been built.

## Robot

![Model preview](outputs/model_preview.png)

| q index | Joints | Description |
|---------|--------|-------------|
| 0-2 | `base_x`, `base_y`, `base_yaw` | holonomic planar base |
| 3-8 | `arm_joint_1` to `arm_joint_6` | yaw, shoulder, elbow, spherical wrist |

- Arm reach is about 1 m from the shoulder. The arm is mounted 0.40 m above the floor.
- End-effector frame: `ee_link` (URDF) and `ee_site` (MJCF).
- 29 collision spheres enclose the base and arm, with the same names in both models.
- MJCF has no velocity limit, so it is stored in the `velocity_limits` numeric.
- Collision spheres do not generate contacts in MuJoCo. Clearance is computed
  geometrically.

`scripts/build_models.py` holds the only robot description. It writes
`models/mobile_manipulator.urdf` and `models/mobile_manipulator.xml`, so do not
edit those files by hand. `scripts/preview_model.py` renders the preview.

## Library

`wbc_robot_model` (`include/wbc/robot_model.hpp`):

```cpp
wbc::RobotModel robot("models/mobile_manipulator.urdf");
robot.update(q, dq);
robot.eePose();                      // SE(3) pose of the end effector
robot.eeJacobian();                  // 6x9, world aligned, [linear; angular]
robot.eeJacobianDotTimesVelocity();  // dJ * dq
robot.massMatrix();                  // M(q)
robot.nonlinearEffects();            // h(q, dq), including gravity
robot.collisionPosition(i);          // sphere center
robot.collisionJacobian(i);          // 3x9
robot.limits();                      // position, velocity, effort
```

`build/wbc_model_check` prints these quantities as JSON:

```bash
echo '{"q": [0,0,0,0,0.5,1,0,0.5,0], "dq": [0,0,0,0,0,0,0,0,0]}' | build/wbc_model_check
```

Largest absolute difference between C++ Pinocchio and MuJoCo over 20 random
states (q, dq):

| Quantity | Max error | Tolerance |
|----------|-----------|-----------|
| End-effector position [m] | 5.4e-16 | 1e-6 |
| End-effector rotation [rad] | 4.9e-12 | 1e-6 |
| End-effector Jacobian, 6x9 | 8.9e-16 | 1e-5 |
| End-effector dJ * dq | 1.1e-14 | 1e-5 |
| Mass matrix M(q), 9x9 | 4.4e-14 | 1e-4 |
| Bias h(q, dq), 9x1 | 5.8e-14 | 1e-4 |
| Collision sphere position [m] | 7.4e-16 | 1e-6 |
| Collision sphere Jacobian, 3x9 | 6.7e-16 | 1e-5 |

## Controllers

### Whole-body QP

`wbc::QpController` (`include/wbc/qp_controller.hpp`, library `wbc_controller`)
solves an acceleration level QP with ProxQP, warm started between calls.

```cpp
wbc::QpController controller("models/mobile_manipulator.urdf");
wbc::TaskTarget target{pose};  // optionally twist and acceleration
std::vector<wbc::Obstacle> obstacles{{position, velocity, radius}};
wbc::ControlOutput out = controller.compute(q, dq, target, obstacles);
// out.tau, out.ddq, out.solved, out.solve_time_us, out.min_clearance
```

Variables are the joint accelerations `ddq` and one slack per soft constraint.

Cost, as weighted least squares:

- End-effector task `J ddq + dJ dq = a_ff + Kp e + Kd (v_des - v)`, where `e` is
  the position error and the world-aligned rotation vector `log3(R_des R')`.
  Both errors are saturated, so distant targets give a bounded speed.
- Posture PD toward a nominal arm pose, projected into the task null space.
- Acceleration toward `-accel_damping * dq`, with separate base and arm weights.
- Torque `M ddq + h`, normalized by the effort limits.
- Slacks, with a large quadratic penalty.

Constraints:

| Constraint | Form | Type |
|------------|------|------|
| Torque | `-tau_max <= M ddq + h <= tau_max` | hard |
| Velocity, all joints | `abs(dq + dt ddq) <= dq_max - margin` | soft |
| Position, arm joints | `h'' + 2 k h' + k^2 h >= 0`, distance to each limit | soft |
| Obstacles | same barrier on `h = distance - radii - safety_margin` | soft |

The torque limits alone are always satisfiable and everything else has a slack,
so the QP stays feasible. Obstacle rows are built for sphere and obstacle pairs
within the influence distance, keeping the most critical ones up to a fixed
count. If the solver fails or the input is not finite, the command falls back to
bias compensation clipped to the torque limits (zero torque if the state itself
is invalid). All parameters are in `wbc::QpParams`.

Raising `w_accel_base` makes the arm do more of a motion. This acts over the
time scale of the motion: the posture task still returns the arm to its nominal
pose afterwards, at a rate set by `w_posture`.

### DLS baseline

`wbc::DlsController` uses the same task and posture PD, a damped least squares
inverse of the Jacobian with a null space posture term, inverse dynamics and
torque clipping. It has no joint limit handling and no obstacle avoidance. It
takes the same inputs and returns the same output type.

### C interface

`build/libwbc_c_api.so` exposes both controllers through a plain C header,
`include/wbc/c_api.h`, and exports only the `wbc_*` functions. Null pointers,
non-finite inputs and C++ exceptions are turned into error codes.
`scripts/wbc_bridge.py` wraps it with ctypes and NumPy:

```python
from wbc_bridge import QPController  # with scripts/ on the path

controller = QPController(control_period=0.002)
out = controller.compute(q, dq, target_pos, target_quat_wxyz,
                         obstacles=[[x, y, z, vx, vy, vz, radius]])
# out.tau, out.ddq, out.solved, out.solve_time_us, out.min_clearance
```

The library is found in `build/`, or in `WBC_BUILD_DIR`.

## Solve time benchmark

5000 consecutive cycles in closed loop with four moving obstacles, Release
build (g++ 13.3, -O3), AMD Ryzen 9 7900X, no real-time scheduling or CPU
pinning. "QP solve" times the ProxQP solve call. "Full cycle" also includes the
model update, building the QP and updating the solver data.

| Time [us] | median | p95 | p99 | max | mean |
|-----------|--------|-----|-----|-----|------|
| QP solve | 17.57 | 34.84 | 42.16 | 59.16 | 21.78 |
| Full cycle | 31.78 | 49.20 | 57.29 | 73.85 | 36.02 |

All solves succeeded, and obstacle constraints were active in 19% of them. The
maximum varies from run to run.

![QP solve time distribution](outputs/qp_latency_bench.png)

## Closed-loop MuJoCo benchmark

MuJoCo simulates the robot at 1 kHz (`mj_step`), the controllers run at 500 Hz
through the C interface and their torques are applied with `qfrc_applied`. Both
controllers get the same initial state, targets and obstacle states, and always
use the nominal URDF.

| Scenario | Task |
|----------|------|
| A | Figure-eight SE(3) target larger than the arm workspace, 14 s |
| B | Small figure-eight target while a crane payload, an operator and a lift AGV cross the robot, 13 s |
| C | Target steps every 2 s, several out of reach in that time, 12 s |
| D | Scenario B with mass and inertia of `arm_link_3` to `arm_link_6` 15% higher in MuJoCo only |

| Scenario | Controller | Pos. RMSE [mm] | Ori. RMSE [deg] | Min clearance [m] | Collisions (frames) | Max torque ratio | Max velocity ratio | Position limit violation [rad] | Solve median / p99 [us] |
|---|---|---|---|---|---|---|---|---|---|
| A | QP-WBC | 0.24 | 0.035 | - | 0 (0) | 0.4742 | 0.98 | 0.0 | 21.37 / 46.04 |
| A | DLS | 0.76 | 0.021 | - | 0 (0) | 0.3576 | 1.4641 | 0.0 | 2.06 / 2.6 |
| B | QP-WBC | 155.8 | 1.002 | 0.0499 | 0 (0) | 1.0 | 0.9921 | 0.0 | 23.57 / 60.26 |
| B | DLS | 0.15 | 0.005 | -0.2017 | 3 (2144) | 0.2799 | 0.5113 | 0.0 | 2.65 / 3.31 |
| C | QP-WBC | 1187.57 | 67.365 | - | 0 (0) | 1.0 | 0.9936 | 0.0 | 29.27 / 50.95 |
| C | DLS | 1207.45 | 70.646 | - | 0 (0) | 1.0 | 31.4266 | 0.02529 | 1.63 / 2.42 |
| D | QP-WBC | 221.08 | 1.206 | 0.0501 | 0 (0) | 1.0 | 0.9928 | 0.0 | 23.89 / 60.39 |
| D | DLS | 14.62 | 1.034 | -0.2688 | 3 (2239) | 0.276 | 0.5197 | 0.0 | 2.71 / 3.79 |

Errors are over the whole run. Clearance is the smallest distance between a
robot collision sphere and an obstacle surface, checked every physics step; a
collision is a negative value, and "frames" counts colliding physics steps.
Torque and velocity ratios are relative to the joint limits. Solve times are
measured in C++: the ProxQP solve for QP-WBC and the control law for DLS, both
without the model update. They vary between runs; everything else is
deterministic.

What the numbers show:

- In B and D, QP-WBC leaves the target to get out of the way and returns to it,
  so its tracking error is much larger than the baseline's. DLS follows the
  target closely while passing through the obstacles.
- In C, both saturate torques, and the errors are dominated by the steps. DLS
  runs far past the joint velocity limits and into the joint stops of MuJoCo.
- In D, neither controller has integral action, so both keep a similar offset
  under the extra mass.

The obstacle paths were chosen so that each one hits the robot when it is not
avoided. Obstacle avoidance uses soft constraints and assumes exact obstacle
states and constant obstacle velocity, so it does not guarantee a positive
clearance for every obstacle motion. It is also purely reactive: an obstacle that
pushes the robot along and stops between it and the target can leave it stuck
there, since no path around is planned.

The operator is seven spheres of 0.10 to 0.40 m radius, defined with its
placement in `scripts/wbc_sim.py`, which the animation shares. They contain the
drawn body over the whole swing of its arms and legs, so they are larger than the
body itself.

![Comparison plots](outputs/wbc_ablation_plots.png)

## ROS 2

`wbc_controller_node` (package `wbc_ros2`) links the C++ libraries directly.
`scripts/mujoco_ros2_bridge.py` runs the MuJoCo plant in lockstep: it publishes
the state of each 500 Hz control step, waits for its torque command and then
advances physics, using the scenarios and metrics of the benchmark above.

### Live run results

Scenario B, QP-WBC, `ros2 launch wbc_ros2 wbc_demo.launch.py`:

| Metric | Value |
|--------|-------|
| Simulated duration [s] | 13.0 |
| Physics / control rate [Hz] | 1000 / 500 |
| Published: `/joint_states`, `/wbc/target_pose`, `/wbc/obstacles` | 6500 each |
| Received: `/wbc/torque_cmd`, `/wbc/diagnostics` | 6500 each |
| Received: `/wbc/markers`, `/tf` | 650 each |
| Timeouts | 0 |
| Loop rate over ROS 2, unpaced, wall clock [Hz] | 1008.5 |
| Position RMSE [mm] | 155.73 |
| Orientation RMSE [deg] | 1.002 |
| Min clearance [m] | 0.0499 |
| Collisions | 0 |
| Max torque ratio | 1.0 |
| Max velocity ratio | 0.9921 |
| Solve time median / p99 / max [us] | 24.63 / 67.58 / 114.64 |
| All solves succeeded | yes |

The loop rate and solve times depend on the machine and vary between runs. The
loop is not paced by default; `realtime:=true` paces it to the 500 Hz wall
clock and held 499.3 Hz in a separate run.

![Live ROS 2 run](outputs/ros2_e2e_preview.png)

### Topics

All poses and velocities are in the `world` frame.

| Topic | Type | Node direction | Content |
|-------|------|----------------|---------|
| `/joint_states` | `sensor_msgs/JointState` | subscribes | position and velocity, matched by joint name |
| `/wbc/target_pose` | `geometry_msgs/PoseStamped` | subscribes | end-effector target |
| `/wbc/obstacles` | `visualization_msgs/MarkerArray` | subscribes | spherical obstacles, see below |
| `/wbc/torque_cmd` | `std_msgs/Float64MultiArray` | publishes | 9 torques in q index order |
| `/wbc/diagnostics` | `std_msgs/Float64MultiArray` | publishes | `[solve_time_us, min_clearance_m, ee_position_error_m, solved_flag, state_stamp_s]` |
| `/wbc/markers` | `visualization_msgs/MarkerArray` | publishes | target, end effector, robot collision spheres, obstacles |
| `/tf` | `tf2_msgs/TFMessage` | publishes | `world` to `base_link`, `ee_link`, `target` |

A command is computed when a joint state arrives, once a target has been
received. `min_clearance_m` is infinite without obstacles.

Obstacle convention:

- One `SPHERE` marker per obstacle, identified by `ns` and `id`.
- Center from `pose.position`, radius `scale.x / 2`.
- Velocity in `text` as `"vx vy vz"`; empty text means zero velocity.
- `DELETE` removes one obstacle and `DELETEALL` removes all of them.

`PoseStamped` carries no velocity, so the node estimates the target twist and
acceleration by backward differences of the stamped targets (no estimate across
gaps longer than 0.05 s). Turn this off with `target_feedforward` for noisy or
jumping targets.

### Node parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `urdf_path` | `models/mobile_manipulator.urdf` of the source tree | robot model |
| `controller_mode` | `qp` | `qp` or `dls` |
| `control_rate_hz` | `500.0` | command rate, sets the QP control period |
| `viz_rate_hz` | `50.0` | rate of TF and markers in state time, 0 disables them |
| `sync_inputs` | `false` | wait for a target and obstacles with the stamp of the joint state (the launch file sets `true`) |
| `target_feedforward` | `true` | estimate target twist and acceleration |

### Launch arguments

| Argument | Default | Meaning |
|----------|---------|---------|
| `controller` | `qp` | `qp` or `dls` |
| `scenario` | `B` | `A`, `B`, `C` or `D` |
| `duration` | `0.0` | simulated seconds, 0 for the scenario default |
| `realtime` | `false` | pace the loop to the wall clock |
| `output_prefix` | `outputs/phase4_ros2` | prefix of `_e2e.json` and `_timeseries.npz`; `_dls` is added for DLS |

The launch ends when the bridge finishes, and fails if the bridge does.

### Environment notes

- MuJoCo is in the environment Python and `rclpy` needs system packages. The
  launch file runs the bridge with both, which by hand is:

  ```bash
  PYTHONPATH="$PYTHONPATH:/usr/lib/python3/dist-packages" \
    $WBC_PYTHON scripts/mujoco_ros2_bridge.py
  ```

  with the node in another terminal:
  `ros2 run wbc_ros2 wbc_controller_node --ros-args -p sync_inputs:=true`.
- The environment and ROS 2 ship different major versions of `tinyxml2`, which
  cannot share a process. The node sets `SKIP_DEFAULT_XML_FILE=1` so that Fast
  DDS does not parse its default profile file. Do not set
  `FASTRTPS_DEFAULT_PROFILES_FILE` for this node: it would crash.

## License

MIT, see `LICENSE`.

**Keywords:** whole-body control, mobile manipulator, quadratic programming
(QP), control barrier functions (CBF), obstacle avoidance, Pinocchio, ProxQP,
C++20, ROS 2 Jazzy, MuJoCo.
