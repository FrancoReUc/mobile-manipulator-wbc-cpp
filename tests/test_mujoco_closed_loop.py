"""C interface from Python and the closed-loop MuJoCo scenarios."""

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import wbc_sim as sim  # noqa: E402
from wbc_bridge import DLSController, QPController, WbcError  # noqa: E402


@pytest.fixture(scope="module")
def qp_runs():
    return {key: sim.simulate(s, "qp") for key, s in sim.SCENARIOS.items()}


@pytest.mark.parametrize("controller_type", [QPController, DLSController])
def test_bridge_torques_match_mujoco_dynamics(controller_type):
    """tau = M ddq + h, with M and h taken from MuJoCo."""
    plant = sim.Plant(sim.SCENARIOS["A"])
    model, data = plant.model, plant.data
    data.qvel[:] = 0.1
    mujoco.mj_forward(model, data)
    position, rotation = plant.ee_pose()
    target = sim.Target(position + (0.1, 0.05, -0.05), rotation, np.zeros(6), np.zeros(6))

    out = controller_type().compute(data.qpos, data.qvel, target.position, target.quat)

    mass = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass)
    assert out.solved
    assert np.all(np.isfinite(out.tau)) and np.any(out.tau != 0.0)
    np.testing.assert_allclose(out.tau, mass @ out.ddq + data.qfrc_bias, atol=1e-6)
    assert out.min_clearance == np.inf


def test_bridge_reports_errors():
    controller = QPController()
    q, position, quat = sim.NOMINAL_Q, np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    with pytest.raises(WbcError):
        controller.compute(q * np.nan, q, position, quat)
    with pytest.raises(WbcError):
        controller.compute(q, q, position, np.zeros(4))
    with pytest.raises(ValueError):
        controller.compute(q[:3], q, position, quat)
    with pytest.raises(WbcError):
        QPController("missing.urdf")


def test_qp_avoids_every_obstacle(qp_runs):
    run = qp_runs["B"]
    assert run["collision_events"] == 0
    assert run["clearance"].min() > 0.0
    assert run["position_error"][-1] < 0.005  # tracking recovers


def test_baseline_collides_in_the_same_scenario():
    run = sim.simulate(sim.SCENARIOS["B"], "dls")
    assert run["collision_events"] > 0
    assert run["clearance"].min() < 0.0


@pytest.mark.parametrize("key", sim.SCENARIOS)
def test_qp_outputs_are_finite_and_within_torque_limits(qp_runs, key):
    run = qp_runs[key]
    for name in ("tau", "qpos", "position_error", "orientation_error", "solve_time_us"):
        assert np.all(np.isfinite(run[name])), name
    assert np.all(run["solved"])
    assert run["torque_ratio"].max() <= 1.0 + 1e-9
