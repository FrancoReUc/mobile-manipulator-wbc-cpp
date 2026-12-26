#!/usr/bin/env python3
"""Plot QP-WBC against the DLS baseline from outputs/phase3_timeseries.npz.

Run scripts/run_benchmark.py first. Writes outputs/wbc_ablation_plots.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from wbc_bridge import ROOT

OUTPUTS = ROOT / "outputs"

# Okabe-Ito colorblind-safe palette.
BLUE, VERMILLION, GREEN = "#0072B2", "#D55E00", "#009E73"
ORANGE, SKY, PURPLE = "#E69F00", "#56B4E9", "#CC79A7"
INK, GRID = "#333333", "#dddddd"

JOINTS = ("base x", "base y", "base yaw", "arm 1", "arm 2", "arm 3", "arm 4", "arm 5", "arm 6")
STYLES = {"qp": ("QP-WBC", BLUE, "-"), "dls": ("DLS", VERMILLION, "--")}


def compare(axis, data, scenario, name, scale=1.0):
    for kind, (label, color, style) in STYLES.items():
        axis.plot(data[f"{scenario}_{kind}_t"], scale * data[f"{scenario}_{kind}_{name}"],
                  color=color, linestyle=style, linewidth=1.6, label=label)


def main() -> None:
    path = OUTPUTS / "phase3_timeseries.npz"
    if not path.is_file():
        raise SystemExit("run scripts/run_benchmark.py first")
    data = np.load(path)

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "text.color": INK,
                         "axes.labelcolor": INK, "legend.frameon": False})
    figure, axes = plt.subplots(3, 2, figsize=(10, 9.6), layout="constrained")
    (error_a, error_b), (clearance, torque), (speed_a, speed_b) = axes

    for axis, key, title in ((error_a, "A", "A: free space"),
                             (error_b, "B", "B: moving obstacles")):
        compare(axis, data, key, "position_error", 1e3)
        axis.set_title(f"End-effector position error, {title}")
        axis.set_ylabel("Error [mm]")
        axis.legend()

    compare(clearance, data, "B", "clearance")
    clearance.axhline(0.0, color=INK, linewidth=1.2, linestyle=":",
                      label="collision threshold")
    low = float(data["B_dls_clearance"].min())
    clearance.axhspan(low - 0.05, 0.0, color=VERMILLION, alpha=0.08, linewidth=0)
    clearance.set_ylim(low - 0.05, 1.35)
    clearance.set_title("Minimum obstacle clearance, B")
    clearance.set_ylabel("Clearance [m]")
    clearance.legend(loc="upper center", ncols=3, fontsize=8.5)

    ratios = data["C_qp_torque_ratio"]
    colors = (BLUE, ORANGE, GREEN, VERMILLION, SKY, PURPLE)
    # The six joints that come closest to their limits.
    for color, joint in zip(colors, sorted(np.argsort(ratios.max(axis=0))[-6:])):
        torque.plot(data["C_qp_t"], ratios[:, joint], color=color, linewidth=1.0,
                    label=JOINTS[joint])
    torque.axhline(1.0, color=INK, linewidth=1.2, linestyle=":", label="limit")
    torque.set_ylim(0.0, 1.45)
    torque.set_title("QP-WBC normalized joint torque, C")
    torque.set_ylabel(r"$|\tau_i| / \tau_{max,i}$")
    torque.legend(ncols=4, fontsize=8, loc="upper center")

    for axis, key in ((speed_a, "A"), (speed_b, "B")):
        time = data[f"{key}_qp_t"]
        axis.plot(time, data[f"{key}_qp_base_speed"], color=BLUE, linewidth=1.6,
                  label="base linear speed [m/s]")
        axis.plot(time, data[f"{key}_qp_arm_speed"], color=ORANGE, linewidth=1.6,
                  label="arm joint speed norm [rad/s]")
        axis.set_title(f"QP-WBC base and arm coordination, {key}")
        axis.set_ylabel("Speed")
        axis.set_ylim(0.0, 1.35 * max(line.get_ydata().max() for line in axis.lines))
        axis.legend(loc="upper right", fontsize=8.5)

    for axis in axes.flat:
        axis.set_xlabel("Time [s]")
        axis.margins(x=0.0)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    output = OUTPUTS / "wbc_ablation_plots.png"
    figure.savefig(output, dpi=170)
    print(f"wrote {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
