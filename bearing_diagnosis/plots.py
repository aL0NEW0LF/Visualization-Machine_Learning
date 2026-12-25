"""Draw the README figures from the feature tables.

    python -m bearing_diagnosis.plots
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .config import BEARINGS, HEALTHY, IMAGES_DIR, INDICATORS
from .dataset import load_run

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
HEALTHY_COLOR = "#b4b4b4"
FAULT_COLORS = {"outer_race": "#257de0", "inner_race": "#f47230", "ball": "#00b894"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def plot_indicator(indicator: str, ylabel: str) -> None:
    """One panel per test: failing bearings in color, healthy ones in gray."""
    column = INDICATORS.index(indicator)
    fig, axes = plt.subplots(3, 1, figsize=(9, 8.4), constrained_layout=True)
    for test, ax in enumerate(axes, 1):
        bearings = [b for b in BEARINGS if b.test == test]
        # Healthy bearings first, so that they stay behind the failing ones.
        for b in sorted(bearings, key=lambda b: b.label != HEALTHY):
            # The rolling median hides one-off spikes; for test 1 this is the x axis.
            values = pd.Series(load_run(b)[:, column]).rolling(15, min_periods=1).median()
            if b.label == HEALTHY:
                first = not ax.lines
                ax.plot(values, color=HEALTHY_COLOR, lw=1.2, label="healthy" if first else None)
                continue
            color = FAULT_COLORS[b.label]
            fault = b.label.replace("_", " ")
            ax.plot(values, color=color, lw=2, label=f"bearing {b.number}, {fault} fault")
            ax.axvline(b.fault_onset, color=color, lw=1.5, ls=(0, (6, 4)))
        ax.set_title(f"Test {test}", loc="left", fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.margins(x=0)
        ax.legend(loc="upper left", frameon=False)
    axes[-1].set_xlabel("Snapshot number (dashed line: start of the failure phase)")
    save(fig, f"{indicator}_over_time")


def save(fig, name: str) -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES_DIR / f"{name}.png", dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    plot_indicator("rms", "RMS vibration")
    plot_indicator("kurtosis", "Excess kurtosis")


if __name__ == "__main__":
    main()
