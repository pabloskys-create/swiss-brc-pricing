"""Shared look of the figures."""

import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def use_style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.labelcolor": MUTED,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]),
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": MUTED,
            "grid.color": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "ytick.major.size": 0,
            "lines.linewidth": 2,
            "legend.frameon": False,
            "figure.figsize": (8, 4),
            "figure.dpi": 110,
            "figure.facecolor": "white",
        }
    )
