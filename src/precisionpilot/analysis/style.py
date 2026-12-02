"""Shared figure style (static report figures, light surface).

Palette: validated reference categorical order; slots 1-3 only (the all-pairs-safe subset).
Baselines are neutral gray.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
NEUTRAL = "#9c9c9c"
NEUTRAL_LIGHT = "#d9d9d9"

# categorical slots in fixed order: PrecisionPilot blue, original method orange, optimum aqua
COLORS = {
    "pilot": "#257de0",           # slot 1 blue   - PrecisionPilot
    "greedy-skip": "#f47230",     # slot 2 orange - the outline's original method
    "random": "#9c9c9c",          # neutral       - baseline
    "exhaustive": "#00b894",      # slot 3 aqua   - optimum / all-INT8
}
SEQ_LIGHT = "#cce3fd"   # blue 100  -> FP16 cells
SEQ_DARK = "#1b64be"    # blue 550  -> INT8 cells
SEQ_MID = "#6aabf1"


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 10, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_2, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2.0,
        "savefig.dpi": 200, "savefig.bbox": "tight",
    })
