"""Parity between the C++ Pinocchio library and MuJoCo on the generated models."""

import json
import os
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BUILD_DIR = Path(os.environ.get("WBC_BUILD_DIR", ROOT / "build"))
MODEL_CHECK = BUILD_DIR / "wbc_model_check"
MJCF = ROOT / "models" / "mobile_manipulator.xml"
URDF = ROOT / "models" / "mobile_manipulator.urdf"

JOINT_NAMES = ["base_x", "base_y", "base_yaw"] + [f"arm_joint_{i}" for i in range(1, 7)]
NUM_SAMPLES = 20


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(MJCF))


def sample_states(model):
    """Random states inside the joint limits (base restricted to the cell)."""
    rng = np.random.default_rng(7)
    lower, upper = model.jnt_range[:, 0].copy(), model.jnt_range[:, 1].copy()
    lower[:3], upper[:3] = (-2.0, -2.0, -np.pi), (2.0, 2.0, np.pi)
    velocity = model.numeric("velocity_limits").data
    for _ in range(NUM_SAMPLES):
        yield rng.uniform(lower, upper), rng.uniform(-velocity, velocity)


def run_model_check(q, dq):
    if not MODEL_CHECK.is_file():
        pytest.fail(f"{MODEL_CHECK} not found: build the project first (see README.md)")
    result = subprocess.run(
        [str(MODEL_CHECK), "--urdf", str(URDF)],
        input=json.dumps({"q": q.tolist(), "dq": dq.tolist()}),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.fixture(scope="module")
def states(model):
    """Pairs of (C++ result, MuJoCo data) for the sampled states."""
    pairs = []
    for q, dq in sample_states(model):
        data = mujoco.MjData(model)
        data.qpos[:], data.qvel[:] = q, dq
        mujoco.mj_forward(model, data)
        pairs.append((run_model_check(q, dq), data))
    return pairs


def site_jacobian(model, data):
    jacobian = np.zeros((6, model.nv))
    mujoco.mj_jacSite(model, data, jacobian[:3], jacobian[3:], model.site("ee_site").id)
    return jacobian


def check(error_report, name, error, tolerance):
    error_report(name, float(error), tolerance)
    assert error < tolerance, f"{name}: {error:.3e} >= {tolerance:.0e}"


def max_abs(a, b):
    return np.max(np.abs(np.asarray(a) - np.asarray(b)))


def test_generated_files_are_up_to_date(tmp_path):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_models.py"), "--output-dir", str(tmp_path)],
        check=True,
        capture_output=True,
    )
    for path in (MJCF, URDF):
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), f"{path.name} is stale"


def test_joint_order_and_limits(model, states):
    assert model.nq == model.nv == len(JOINT_NAMES)
    assert [model.joint(i).name for i in range(model.njnt)] == JOINT_NAMES
    assert list(model.jnt_qposadr) == list(range(9))
    assert list(model.jnt_dofadr) == list(range(9))
    limits = states[0][0]["limits"]
    np.testing.assert_allclose(limits["position_lower"], model.jnt_range[:, 0], atol=1e-9)
    np.testing.assert_allclose(limits["position_upper"], model.jnt_range[:, 1], atol=1e-9)
    np.testing.assert_allclose(limits["effort"], model.jnt_actfrcrange[:, 1], atol=1e-9)
    np.testing.assert_allclose(limits["velocity"], model.numeric("velocity_limits").data, atol=1e-9)


def test_end_effector_pose(model, states, error_report):
    site = model.site("ee_site").id
    for cpp, data in states:
        check(error_report, "EE position [m]",
              np.linalg.norm(cpp["ee_position"] - data.site_xpos[site]), 1e-6)
        mujoco_rotation = data.site_xmat[site].reshape(3, 3)
        delta = Rotation.from_matrix(mujoco_rotation.T @ np.array(cpp["ee_rotation"]))
        check(error_report, "EE rotation [rad]", delta.magnitude(), 1e-6)


def test_end_effector_jacobian(model, states, error_report):
    for cpp, data in states:
        check(error_report, "EE Jacobian 6x9",
              max_abs(cpp["ee_jacobian"], site_jacobian(model, data)), 1e-5)


def test_end_effector_jacobian_derivative(model, states, error_report):
    site = model.site("ee_site").id
    for cpp, data in states:
        jacobian_dot = np.zeros((6, model.nv))
        mujoco.mj_jacDot(model, data, jacobian_dot[:3], jacobian_dot[3:],
                         data.site_xpos[site], model.site_bodyid[site])
        check(error_report, "EE dJ*dq",
              max_abs(cpp["ee_jacobian_dot_dq"], jacobian_dot @ data.qvel), 1e-5)


def test_mass_matrix(model, states, error_report):
    for cpp, data in states:
        mass = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass)
        check(error_report, "Mass matrix M(q) 9x9", max_abs(cpp["mass_matrix"], mass), 1e-4)


def test_nonlinear_effects(states, error_report):
    for cpp, data in states:
        check(error_report, "Bias h(q, dq) 9x1",
              max_abs(cpp["nonlinear_effects"], data.qfrc_bias), 1e-4)


def test_collision_spheres(model, states, error_report):
    mujoco_names = {
        model.geom(i).name for i in range(model.ngeom) if model.geom_group[i] == 3
    }
    assert {s["name"] for s in states[0][0]["collision_spheres"]} == mujoco_names
    for cpp, data in states:
        for sphere in cpp["collision_spheres"]:
            geom = model.geom(sphere["name"]).id
            assert sphere["radius"] == pytest.approx(model.geom_size[geom, 0], abs=1e-9)
            check(error_report, "Collision sphere position [m]",
                  np.linalg.norm(sphere["position"] - data.geom_xpos[geom]), 1e-6)
            jacobian = np.zeros((3, model.nv))
            mujoco.mj_jac(model, data, jacobian, None,
                          data.geom_xpos[geom], model.geom_bodyid[geom])
            check(error_report, "Collision sphere Jacobian 3x9",
                  max_abs(sphere["jacobian"], jacobian), 1e-5)


@pytest.mark.parametrize(
    "state",
    ["", "{}", '{"q": [0, 0], "dq": [0]}', '{"q": [0,0,0,0,0,0,0,0,nan]}'],
)
def test_model_check_rejects_bad_input(state):
    result = subprocess.run(
        [str(MODEL_CHECK)], input=state, capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "expected" in result.stderr


def surface_points(model, geom):
    """Surface samples of a visual box or cylinder, in its body frame."""
    size = model.geom_size[geom]
    steps = np.linspace(-1.0, 1.0, 9)
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        local = [
            size * (x, y, z)
            for x in steps
            for y in steps
            for z in steps
            if max(abs(x), abs(y), abs(z)) == 1.0
        ]
    else:
        radius, half = size[:2]
        angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        local = [
            np.array([radius * np.cos(a), radius * np.sin(a), half * z])
            for a in angles
            for z in steps
        ]
    rotation = Rotation.from_quat(model.geom_quat[geom], scalar_first=True)
    return rotation.apply(local) + model.geom_pos[geom]


def test_collision_spheres_cover_the_robot(model):
    """Obstacle avoidance relies on the spheres enclosing every visual solid."""
    uncovered = {}
    for body in range(1, model.nbody):
        geoms = np.flatnonzero(model.geom_bodyid == body)
        spheres = geoms[model.geom_group[geoms] == 3]
        for geom in geoms[model.geom_group[geoms] == 1]:
            for point in surface_points(model, geom):
                distance = np.linalg.norm(model.geom_pos[spheres] - point, axis=1)
                gap = np.min(distance - model.geom_size[spheres, 0])
                if gap > 1e-9:
                    name = f"{model.body(body).name} geom at {model.geom_pos[geom]}"
                    uncovered[name] = max(gap, uncovered.get(name, 0.0))
    assert not uncovered, "\n".join(f"{k}: {v:.3f} m outside" for k, v in uncovered.items())
