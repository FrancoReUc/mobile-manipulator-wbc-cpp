"""Closed-loop MuJoCo simulation of the controllers and the benchmark scenarios.

Physics runs at 1 kHz with mj_step, control at 500 Hz. Torques are applied
through qfrc_applied and held between control steps. The controllers always use
the nominal URDF. Obstacles are prescribed spheres: the controllers get their
exact position and velocity, and clearance is computed geometrically from the
MuJoCo collision sphere positions. Nothing here is random.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import mujoco
import numpy as np

from wbc_bridge import DOF, ROOT, DLSController, QPController

MJCF = ROOT / "models" / "mobile_manipulator.xml"
JOINT_NAMES = ["base_x", "base_y", "base_yaw"] + [f"arm_joint_{i}" for i in range(1, 7)]

PHYSICS_DT = 0.001
CONTROL_DECIMATION = 2
CONTROL_DT = PHYSICS_DT * CONTROL_DECIMATION

NOMINAL_Q = np.array([0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 0.0, 0.5, 0.0])
CONTROLLERS = {"qp": "QP-WBC", "dls": "DLS"}


@dataclass
class Target:
    position: np.ndarray
    rotation: np.ndarray  # 3x3, world frame
    twist: np.ndarray  # [linear; angular]
    acceleration: np.ndarray

    @property
    def quat(self) -> np.ndarray:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, self.rotation.ravel())
        return quat


@dataclass(frozen=True)
class Scenario:
    key: str
    title: str
    duration: float
    target: Callable  # (t, start position, start rotation) -> Target
    obstacles: Callable  # (t, start position) -> (N, 7) array
    mass_scale: float = 1.0
    scaled_bodies: tuple[str, ...] = ()


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _ramped_time(t, ramp=2.0):
    """Path time and its two derivatives, starting from rest."""
    if t >= ramp:
        return t - 0.5 * ramp, 1.0, 0.0
    x = t / ramp
    return ramp * (x**3 - 0.5 * x**4), 3 * x**2 - 2 * x**3, (6 * x - 6 * x**2) / ramp


def figure_eight(t, p0, r0, amplitude, period, yaw=0.0, pitch=0.0) -> Target:
    """Figure-eight around p0 with an optional yaw and pitch oscillation."""
    s, ds, dds = _ramped_time(t)
    w = 2.0 * np.pi / period
    amplitude = np.asarray(amplitude, dtype=float)
    frequency = np.array([w, 2.0 * w, w])
    # x starts with zero offset like y and z, so the path begins at p0.
    offset = amplitude * np.sin(frequency * s)
    d_offset = amplitude * frequency * np.cos(frequency * s)
    dd_offset = -amplitude * frequency**2 * np.sin(frequency * s)

    a, da, dda = (yaw * np.sin(w * s), yaw * w * np.cos(w * s), -yaw * w * w * np.sin(w * s))
    b, db, ddb = (pitch * np.sin(w * s), pitch * w * np.cos(w * s),
                  -pitch * w * w * np.sin(w * s))
    rz = _rot_z(a)
    z, y = np.array([0.0, 0.0, 1.0]), rz[:, 1]
    omega = z * da * ds + y * db * ds
    alpha = (z * (dda * ds**2 + da * dds) + y * (ddb * ds**2 + db * dds)
             + np.cross(z, y) * da * db * ds**2)
    return Target(
        p0 + offset,
        rz @ _rot_y(b) @ r0,
        np.concatenate([d_offset * ds, omega]),
        np.concatenate([dd_offset * ds**2 + d_offset * dds, alpha]),
    )


def _free_space_target(t, p0, r0):
    return figure_eight(t, p0, r0, (0.60, 0.80, 0.25), 10.0, yaw=0.8, pitch=0.3)


def _obstacle_task_target(t, p0, r0):
    return figure_eight(t, p0, r0, (0.12, 0.25, 0.10), 6.0)


# Scenario C: position offsets from the start and yaw, pitch, held 2 s each.
_STEPS = (
    ((0.0, 0.0, 0.0), 0.0, 0.0),
    ((1.2, 0.9, 0.7), 1.5, -0.8),
    ((-1.6, -0.8, -0.6), -2.0, 1.2),
    ((0.2, 0.0, 1.0), 0.0, -1.5),
    ((-0.6, 0.1, -0.35), 3.0, 0.0),
    ((0.0, 0.0, 0.0), 0.0, 0.0),
)
STEP_HOLD = 2.0


def _step_target(t, p0, r0):
    offset, yaw, pitch = _STEPS[min(int(t / STEP_HOLD), len(_STEPS) - 1)]
    return Target(p0 + offset, _rot_z(yaw) @ _rot_y(pitch) @ r0, np.zeros(6), np.zeros(6))


def _no_obstacles(t, p0):
    return np.zeros((0, 7))


def _sweep(t, start, end, t0, duration):
    """Smooth pass from start to end, at rest before t0 and after t0 + duration."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    x = np.clip((t - t0) / duration, 0.0, 1.0)
    position = start + (end - start) * 0.5 * (1.0 - np.cos(np.pi * x))
    velocity = (end - start) * 0.5 * np.pi / duration * np.sin(np.pi * x)
    return position, velocity


# The operator of scripts/render_demo.py, shared with it so that the drawing and
# the spheres cannot disagree. The body walks beside the path of the toolbox, on
# the far side from the robot and behind it, and is turned toward the toolbox.
OPERATOR_SIDE, OPERATOR_TRAIL = 0.45, 0.40
OPERATOR_REACH = float(np.hypot(OPERATOR_SIDE, OPERATOR_TRAIL))

# Spheres that together contain the whole drawn operator over the full swing of
# the arm and legs. The first one is centered on the toolbox. The others are
# (forward, left, height above the floor, radius) in the body frame, fitted for a
# toolbox carried at a height of 0.70 m.
OPERATOR_TOOLBOX_RADIUS = 0.17
OPERATOR_BODY_SPHERES = (
    (0.40, 0.10, 0.90, 0.18),  # forearm and hand
    (0.19, 0.19, 1.02, 0.10),  # upper arm and left shoulder
    (0.00, -0.03, 1.19, 0.34),  # chest, shoulders, right upper arm
    (0.01, 0.00, 1.61, 0.14),  # head and hard hat
    (-0.00, -0.02, 0.77, 0.36),  # hips, thighs, right forearm
    (0.05, 0.01, 0.18, 0.40),  # shins and boots
)

# (start, end) relative to the start of the end effector, start time, duration,
# radius. Each one crosses the workspace once and then stays out of the way.
_CRANE = ((0.05, 1.30, 0.00), (0.00, -1.30, 0.05), 1.0, 5.0, 0.11)  # through the gripper
_TOOLBOX = ((-0.15, -1.40, -0.11), (-0.05, 1.30, -0.11), 3.5, 5.0,
            OPERATOR_TOOLBOX_RADIUS)  # across the arm, at constant height
_AGV = ((0.10, 1.30, -0.55), (-0.60, -1.30, -0.50), 6.0, 4.5, 0.13)  # low, at the base

# Rows of the obstacle array that belong to each object. The first operator row
# is the toolbox.
_OPERATOR_END = 2 + len(OPERATOR_BODY_SPHERES)
OBSTACLE_ROWS = {
    "crane": slice(0, 1),
    "operator": slice(1, _OPERATOR_END),
    "agv": slice(_OPERATOR_END, _OPERATOR_END + 1),
}


def operator_frame(direction):
    """Body position (x, y) relative to the toolbox, and the body rotation.

    direction is the walking direction. The body frame has x toward the toolbox,
    y to the left and z up.
    """
    travel = np.asarray(direction[:2], dtype=float)
    travel = travel / np.linalg.norm(travel)
    left_of_travel = np.array([-travel[1], travel[0]])
    body = -OPERATOR_SIDE * left_of_travel - OPERATOR_TRAIL * travel
    forward = np.array([*(-body / np.linalg.norm(body)), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return body, np.column_stack([forward, np.cross(up, forward), up])


def _obstacle_row(t, p0, obstacle):
    start, end, t0, duration, radius = obstacle
    position, velocity = _sweep(t, p0 + start, p0 + end, t0, duration)
    return [*position, *velocity, radius]


def _moving_obstacles(t, p0):
    toolbox = _obstacle_row(t, p0, _TOOLBOX)
    body, rotation = operator_frame(np.subtract(_TOOLBOX[1], _TOOLBOX[0]))
    origin = np.array([toolbox[0] + body[0], toolbox[1] + body[1], 0.0])
    cluster = [[*(origin + rotation @ (x, y, z)), *toolbox[3:6], radius]
               for x, y, z, radius in OPERATOR_BODY_SPHERES]
    return np.array([_obstacle_row(t, p0, _CRANE), toolbox, *cluster,
                     _obstacle_row(t, p0, _AGV)])


SCENARIOS = {
    s.key: s
    for s in (
        Scenario("A", "Moving SE(3) target in free space", 14.0, _free_space_target,
                 _no_obstacles),
        Scenario("B", "Moving obstacles", 13.0, _obstacle_task_target, _moving_obstacles),
        Scenario("C", "Limit stress test", STEP_HOLD * len(_STEPS), _step_target,
                 _no_obstacles),
        Scenario("D", "Model mismatch with obstacles", 13.0, _obstacle_task_target,
                 _moving_obstacles, mass_scale=1.15,
                 scaled_bodies=tuple(f"arm_link_{i}" for i in range(3, 7))),
    )
}


class Plant:
    """The MuJoCo model, optionally with heavier bodies than the nominal one."""

    def __init__(self, scenario: Scenario):
        self.model = mujoco.MjModel.from_xml_path(str(MJCF))
        self.model.opt.timestep = PHYSICS_DT
        for name in scenario.scaled_bodies:
            body = self.model.body(name).id
            self.model.body_mass[body] *= scenario.mass_scale
            self.model.body_inertia[body] *= scenario.mass_scale
        self.data = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, self.data)

        # The controllers use this joint order for q, dq and tau.
        names = [self.model.joint(i).name for i in range(self.model.njnt)]
        if (names != JOINT_NAMES or list(self.model.jnt_qposadr) != list(range(DOF))
                or list(self.model.jnt_dofadr) != list(range(DOF))):
            raise RuntimeError(f"unexpected joint order: {names}")

        self.effort = self.model.jnt_actfrcrange[:, 1].copy()
        self.lower, self.upper = self.model.jnt_range.T.copy()
        self.velocity_limit = self.model.numeric("velocity_limits").data.copy()
        self.spheres = np.flatnonzero(self.model.geom_group == 3)
        self.radii = self.model.geom_size[self.spheres, 0].copy()
        self.site = self.model.site("ee_site").id

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = NOMINAL_Q
        mujoco.mj_forward(self.model, self.data)

    def ee_pose(self):
        return (self.data.site_xpos[self.site].copy(),
                self.data.site_xmat[self.site].reshape(3, 3).copy())

    def clearance(self, obstacles: np.ndarray) -> float:
        if len(obstacles) == 0:
            return np.inf
        centers = self.data.geom_xpos[self.spheres]
        distance = np.linalg.norm(centers[:, None, :] - obstacles[None, :, :3], axis=2)
        return float(np.min(distance - self.radii[:, None] - obstacles[None, :, 6]))


def make_controller(kind: str):
    if kind == "qp":
        return QPController(control_period=CONTROL_DT)
    return DLSController()


def rotation_angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip(0.5 * (np.trace(a.T @ b) - 1.0), -1.0, 1.0)))


def simulate(scenario: Scenario, kind: str, duration: float | None = None,
             controller=None) -> dict:
    """Run one controller through one scenario.

    controller replaces the local one of the given kind; it needs the same
    compute() method.

    Returns arrays with one row per control step. Clearance, joint limit and
    velocity values are the worst over the physics steps of that period, and
    collision_steps counts the colliding physics steps.
    """
    plant = Plant(scenario)
    model, data = plant.model, plant.data
    if controller is None:
        controller = make_controller(kind)
    p0, r0 = plant.ee_pose()
    steps = round((scenario.duration if duration is None else duration) / CONTROL_DT)

    log: dict[str, list] = {}
    colliding = False
    events = 0
    for k in range(steps):
        t = k * CONTROL_DT
        target = scenario.target(t, p0, r0)
        obstacles = scenario.obstacles(t, p0)
        out = controller.compute(data.qpos.copy(), data.qvel.copy(), target.position,
                                 target.quat, target.twist, target.acceleration, obstacles)

        clearance, violation, collision_steps = np.inf, 0.0, 0
        data.qfrc_applied[:] = out.tau
        for substep in range(1, CONTROL_DECIMATION + 1):
            mujoco.mj_step(model, data)
            mujoco.mj_kinematics(model, data)
            now = t + substep * PHYSICS_DT
            obstacles = scenario.obstacles(now, p0)
            c = plant.clearance(obstacles)
            clearance = min(clearance, c)
            collision_steps += c < 0.0
            events += c < 0.0 and not colliding
            colliding = c < 0.0
            violation = max(violation, float(np.max(data.qpos - plant.upper)),
                            float(np.max(plant.lower - data.qpos)))

        now = t + CONTROL_DT
        target = scenario.target(now, p0, r0)
        position, rotation = plant.ee_pose()
        row = {
            "t": now,
            "position_error": np.linalg.norm(target.position - position),
            "orientation_error": rotation_angle(target.rotation, rotation),
            "clearance": clearance,
            "collision_steps": collision_steps,
            "limit_violation": violation,
            "torque_ratio": np.abs(out.tau) / plant.effort,
            "velocity_ratio": np.max(np.abs(data.qvel) / plant.velocity_limit),
            "base_speed": np.linalg.norm(data.qvel[:2]),
            "arm_speed": np.linalg.norm(data.qvel[3:]),
            "solve_time_us": out.solve_time_us,
            "solved": out.solved,
            "tau": out.tau,
            "qpos": data.qpos.copy(),
            "ee_position": position,
            "target_position": target.position,
            "obstacles": obstacles,
        }
        for name, value in row.items():
            log.setdefault(name, []).append(value)

    result = {name: np.array(values) for name, values in log.items()}
    result["collision_events"] = events
    result["start_position"] = p0
    return result


def metrics(run: dict) -> dict:
    """Summary of one run, ready for JSON."""
    last_second = run["t"] > run["t"][-1] - 1.0
    has_obstacles = run["obstacles"].shape[1] > 0
    rms = lambda x: float(np.sqrt(np.mean(np.square(x))))
    return {
        "position_rmse_mm": round(1e3 * rms(run["position_error"]), 2),
        "orientation_rmse_deg": round(float(np.degrees(rms(run["orientation_error"]))), 3),
        "final_second_position_rmse_mm": round(1e3 * rms(run["position_error"][last_second]), 2),
        "min_clearance_m": round(float(run["clearance"].min()), 4) if has_obstacles else None,
        "collision_count": int(run["collision_events"]),
        "collision_frames": int(run["collision_steps"].sum()),
        "max_torque_ratio": round(float(run["torque_ratio"].max()), 4),
        "max_joint_limit_violation_rad": round(float(run["limit_violation"].max()), 5),
        "max_velocity_ratio": round(float(run["velocity_ratio"].max()), 4),
        "solve_time_us_median": round(float(np.median(run["solve_time_us"])), 2),
        "solve_time_us_p99": round(float(np.percentile(run["solve_time_us"], 99)), 2),
        "unsolved_steps": int(np.sum(~run["solved"])),
    }
