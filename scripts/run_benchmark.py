#!/usr/bin/env python3
"""Run QP-WBC against the DLS baseline in MuJoCo on four scenarios.

Writes outputs/phase3_benchmark.json (metrics and settings) and
outputs/phase3_timeseries.npz (per control step data for the plots). Everything
except the solve times is deterministic.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

import wbc_sim as sim
from wbc_bridge import ROOT, load_library

OUTPUTS = ROOT / "outputs"
SERIES = ("t", "position_error", "orientation_error", "clearance", "torque_ratio",
          "base_speed", "arm_speed")


def settings() -> dict:
    return {
        "library_version": load_library().wbc_version().decode(),
        "mujoco_version": mujoco.__version__,
        "physics_rate_hz": round(1.0 / sim.PHYSICS_DT),
        "control_rate_hz": round(1.0 / sim.CONTROL_DT),
        "random_seed": None,
        "note": "no random inputs; only the solve times vary between runs",
    }


def table(report: dict) -> str:
    lines = [
        "| Scenario | Controller | Pos. RMSE [mm] | Ori. RMSE [deg] | Min clearance [m] "
        "| Collisions (frames) | Max torque ratio | Max velocity ratio "
        "| Position limit violation [rad] "
        "| Solve median / p99 [us] |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, scenario in report["scenarios"].items():
        for kind, label in sim.CONTROLLERS.items():
            m = scenario["controllers"][kind]
            clearance = m["min_clearance_m"]
            lines.append(
                f"| {key} | {label} | {m['position_rmse_mm']} | {m['orientation_rmse_deg']} "
                f"| {'-' if clearance is None else clearance} "
                f"| {m['collision_count']} ({m['collision_frames']}) | {m['max_torque_ratio']} "
                f"| {m['max_velocity_ratio']} | {m['max_joint_limit_violation_rad']} "
                f"| {m['solve_time_us_median']} / {m['solve_time_us_p99']} |")
    return "\n".join(lines)


def main() -> None:
    report = {"settings": settings(), "scenarios": {}}
    series = {}
    for key, scenario in sim.SCENARIOS.items():
        entry = {
            "title": scenario.title,
            "duration_s": scenario.duration,
            "mass_scale": scenario.mass_scale,
            "scaled_bodies": list(scenario.scaled_bodies),
            "controllers": {},
        }
        for kind in sim.CONTROLLERS:
            run = sim.simulate(scenario, kind)
            entry["controllers"][kind] = sim.metrics(run)
            for name in SERIES:
                series[f"{key}_{kind}_{name}"] = run[name].astype(np.float32)
        report["scenarios"][key] = entry

    OUTPUTS.mkdir(exist_ok=True)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (OUTPUTS / "phase3_benchmark.json").write_text(text, encoding="ascii")
    np.savez_compressed(OUTPUTS / "phase3_timeseries.npz", **series)

    for key, scenario in report["scenarios"].items():
        print(f"{key}: {scenario['title']}")
    print(table(report))
    print("wrote outputs/phase3_benchmark.json and outputs/phase3_timeseries.npz")


if __name__ == "__main__":
    main()
