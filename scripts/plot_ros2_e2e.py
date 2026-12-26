#!/usr/bin/env python3
"""Plot the live ROS 2 run recorded by scripts/mujoco_ros2_bridge.py.

Reads outputs/phase4_ros2_e2e.json and outputs/phase4_ros2_timeseries.npz,
writes outputs/ros2_e2e_preview.png.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from wbc_bridge import ROOT

OUTPUTS = ROOT / "outputs"

# Okabe-Ito colorblind-safe palette.
BLUE, VERMILLION, GREEN, ORANGE = "#0072B2", "#D55E00", "#009E73", "#E69F00"
INK, GRID = "#333333", "#dddddd"


def reference_line(axis, value, label):
    axis.axhline(value, color=INK, linewidth=1.1, linestyle=":")
    axis.annotate(label, (0.99, value), xycoords=("axes fraction", "data"), xytext=(0, 3),
                  textcoords="offset points", ha="right", va="bottom", fontsize=8.5)


def main() -> None:
    json_path = OUTPUTS / "phase4_ros2_e2e.json"
    npz_path = OUTPUTS / "phase4_ros2_timeseries.npz"
    if not (json_path.is_file() and npz_path.is_file()):
        raise SystemExit("run the ROS 2 demo launch first (see README.md)")
    report = json.loads(json_path.read_text())
    data = np.load(npz_path)
    t = data["t"]

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "text.color": INK,
                         "axes.labelcolor": INK})
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout="constrained")
    (error, clearance), (torque, solve) = axes

    error.plot(t, 1e3 * data["position_error"], color=BLUE, linewidth=1.6)
    error.set_title(f"End-effector tracking error (RMSE {report['position_rmse_mm']} mm)")
    error.set_ylabel("Position error [mm]")
    error.set_ylim(bottom=0.0)

    clearance.plot(t, data["clearance"], color=GREEN, linewidth=1.6)
    clearance.set_title(f"Obstacle clearance (minimum {report['min_clearance_m']} m)")
    clearance.set_ylabel("Smallest clearance [m]")
    clearance.set_ylim(-0.1, 1.05 * data["clearance"].max())
    clearance.axhspan(-0.1, 0.0, color=VERMILLION, alpha=0.1, linewidth=0)
    reference_line(clearance, 0.0, "collision below")

    torque.plot(t, data["torque_ratio"].max(axis=1), color=ORANGE, linewidth=1.2)
    torque.set_title(f"Torque ratio, worst joint (maximum {report['max_torque_ratio']})")
    torque.set_ylabel(r"$\max_i |\tau_i| / \tau_{max,i}$")
    torque.set_ylim(0.0, 1.15)
    reference_line(torque, 1.0, "torque limit")

    times = data["solve_time_us"]
    solve.plot(t, times, color=BLUE, linestyle="none", marker=".", markersize=2.0, alpha=0.5)
    solve.set_yscale("log")
    solve.set_ylim(0.7 * times.min(), 1.3 * times.max())
    ticks = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
             if 0.7 * times.min() <= v <= 1.3 * times.max()]
    solve.set_yticks(ticks, labels=[str(v) for v in ticks])
    solve.yaxis.set_minor_formatter(NullFormatter())
    solve.set_title(
        f"Solve time [us]: median {report['solve_time_us_median']}, "
        f"p99 {report['solve_time_us_p99']}, max {report['solve_time_us_max']}")
    solve.set_ylabel("Solve time [us], log scale")
    reference_line(solve, report["solve_time_us_p99"], "p99")

    for axis in axes.flat:
        axis.set_xlabel("Simulated time [s]")
        axis.margins(x=0.0)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    figure.suptitle(
        f"Live ROS 2 run, scenario {report['scenario']}, "
        f"{report['controller_mode'].upper()} controller: "
        f"{report['control_steps']} commands, {report['timeouts']} timeouts, "
        f"{report['collision_count']} collisions", fontsize=11.5)

    output = OUTPUTS / "ros2_e2e_preview.png"
    figure.savefig(output, dpi=170)
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
