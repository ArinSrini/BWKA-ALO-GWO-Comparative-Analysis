"""2-D landscapes of the twelve benchmark functions (D = 2 slices).

    python experiments/plot_landscapes.py   # -> figures/benchmark_landscapes.png
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from metaheuristics import BENCHMARKS  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"])
# Zoomed windows where the full box hides the structure
ZOOM = {"F12": (-30, 30), "F9": (-10, 10)}


def main(path=os.path.join(ROOT, "figures", "benchmark_landscapes.png")):
    fig = plt.figure(figsize=(16, 11.5))
    for k, (name, b) in enumerate(BENCHMARKS.items(), 1):
        lo, hi = ZOOM.get(name, (b.lb, b.ub))
        g = np.linspace(lo, hi, 161)
        X, Y = np.meshgrid(g, g)
        pts = np.column_stack([X.ravel(), Y.ravel()])
        Z = b.func(pts).reshape(X.shape)
        ax = fig.add_subplot(3, 4, k, projection="3d")
        ax.plot_surface(X, Y, Z, cmap=SEQ, linewidth=0, antialiased=True, rcount=80, ccount=80)
        ax.contour(X, Y, Z, zdir="z", offset=Z.min(), levels=12, cmap=SEQ, linewidths=0.6)
        zoom = "  (zoomed)" if name in ZOOM else ""
        ax.set_title(f"{name}: {b.label}{zoom}\n{b.modality}, x ∈ [{b.lb}, {b.ub}]",
                     fontsize=10, color="#191919")
        ax.tick_params(labelsize=7, colors="#666666")
        ax.set_xlabel("$x_1$", fontsize=8)
        ax.set_ylabel("$x_2$", fontsize=8)
        ax.view_init(elev=28, azim=-60)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor("white")
            axis._axinfo["grid"]["color"] = "#e6e6e6"
    fig.suptitle("Benchmark suite F1-F12 (2-D slices of the D-dimensional functions)",
                 fontsize=14, fontweight="bold", color="#191919", y=0.995)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    print("wrote", path)


if __name__ == "__main__":
    main()
