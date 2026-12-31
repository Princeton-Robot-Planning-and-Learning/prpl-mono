"""Sizes, fonts and colors for PRPL lab figures.

Import this before plotting.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

COLUMN, FULL = 3.5, 7.1  # inches: one column, full page width (IEEE two-column)
OURS = "#1A9850"
BASELINES = ["#555555", "#0072B2", "#E69F00", "#CC79A7"]

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,  # editable text, no Type 3 fonts
        "savefig.dpi": 300,  # photos inside the PDF
    }
)


def band(
    ax: plt.Axes,
    x: np.ndarray,
    runs: np.ndarray,
    color: str,
    label: str,
    *,
    direct_label: bool = True,
) -> None:
    """Mean line with a one-standard-error band and optional right-end label.

    The shape of runs is (n_seeds, len(x)).
    """
    mean = runs.mean(0)
    se = runs.std(0, ddof=1) / len(runs) ** 0.5
    ax.plot(x, mean, color=color, label=label)
    ax.fill_between(x, mean - se, mean + se, color=color, alpha=0.2, lw=0)
    if direct_label:
        ax.annotate(
            label,
            (x[-1], mean[-1]),
            xytext=(4, 0),
            textcoords="offset points",
            color=color,
            va="center",
        )
