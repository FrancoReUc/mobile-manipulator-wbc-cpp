#!/usr/bin/env python3
"""Plot the QP solve time distribution measured by build/wbc_bench.

Reads outputs/phase2_bench.json and outputs/phase2_bench_samples.csv and writes
outputs/qp_latency_bench.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

OUTPUTS = Path(__file__).resolve().parents[1] / "outputs"

# Okabe-Ito colorblind-safe palette.
BLUE = "#0072B2"
VERMILLION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
BLACK = "#000000"
INK = "#333333"
GRID = "#dddddd"


def main() -> None:
    report = json.loads((OUTPUTS / "phase2_bench.json").read_text(encoding="ascii"))
    samples = np.loadtxt(OUTPUTS / "phase2_bench_samples.csv", delimiter=",",
                         skiprows=1, ndmin=2)
    solve = np.sort(samples[:, 0])
    stats = report["solve_time_us"]

    low = 0.8 * solve[0]
    high = 1.3 * max(solve[-1], 2000.0)
    bins = np.geomspace(low, high, 120)

    figure, (top, bottom) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 6.5), layout="constrained")

    top.hist(solve, bins=bins, color=BLUE)
    top.set_yscale("log")
    top.set_ylabel("Solves per bin (log)")

    bottom.plot(solve, np.arange(1, solve.size + 1) / solve.size, color=BLUE,
                linewidth=2)
    bottom.set_ylim(0.0, 1.02)
    bottom.set_ylabel("Cumulative fraction")
    bottom.set_xlabel("QP solve time [us] (log scale)")

    markers = (
        ("median", stats["median"], GREEN, "-"),
        ("p95", stats["p95"], PURPLE, "--"),
        ("p99", stats["p99"], BLACK, ":"),
    )
    budgets = (("1 kHz budget (1000 us)", 1000.0),
               ("500 Hz budget (2000 us)", 2000.0))
    for axis in (top, bottom):
        for name, value, color, style in markers:
            axis.axvline(value, color=color, linestyle=style, linewidth=1.6,
                         label=f"{name}: {value:.0f} us")
        for _, value in budgets:
            axis.axvline(value, color=VERMILLION, linewidth=1.6)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)

    for name, value in budgets:
        top.text(value * 0.97, 0.96, name, rotation=90, ha="right", va="top",
                 color=INK, fontsize=9, transform=top.get_xaxis_transform())
    bottom.legend(loc="center right", bbox_to_anchor=(0.8, 0.5), frameon=False)

    top.set_xscale("log")
    top.set_xlim(low, high)
    bottom.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    bottom.xaxis.set_minor_formatter(FuncFormatter(
        lambda x, _: f"{x:g}" if f"{x:e}"[0] in "25" else ""))

    top.set_title(
        f"Whole-body QP solve time: {report['num_solves']} solves, "
        f"{report['num_obstacles']} moving obstacles, max {stats['max']:.0f} us",
        color=INK)

    path = OUTPUTS / "qp_latency_bench.png"
    figure.savefig(path, dpi=150)
    print(f"wrote {path.relative_to(OUTPUTS.parent)}")


if __name__ == "__main__":
    main()
