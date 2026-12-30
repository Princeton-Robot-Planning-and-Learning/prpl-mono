"""Draws examples/line-plot-made-up-data.png. Copy this file to start your own plot.

Run from anywhere: python line_plot.py
Needs numpy and matplotlib. The curves are random numbers, not results.
Use right-end labels for well-separated curves. If the labels overlap,
set direct_labels = False to use a standard legend.
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # the folder that holds prpl_style.py
from prpl_style import BASELINES, COLUMN, OURS, band, plt

rng = np.random.default_rng(0)
x = np.arange(21)
seeds = 10

# Replace these with your logged runs: one array per method, shaped (seeds, len(x)).
methods = [
    ("Ours", OURS, 4),
    ("Baseline A", BASELINES[0], 9),
    ("Baseline B", BASELINES[1], 16),
    ("Baseline C", BASELINES[2], 30),
]

direct_labels = True
fig, ax = plt.subplots(figsize=(COLUMN, 2.0))
for name, color, rate in methods:
    runs = 100 * (1 - np.exp(-x / rate)) + rng.normal(0, 5, (seeds, len(x)))
    band(ax, x, np.clip(runs, 0, 100), color, name, direct_label=direct_labels)
if not direct_labels:
    ax.legend(loc="lower right")

ax.set(
    xlabel="Human resets (#)",
    ylabel="Task success (%)",
    xlim=(0, 20),
    ylim=(0, 105),
    xticks=range(0, 21, 5),
)
# Delete this line once the data is real.
ax.text(
    0.98,
    0.04,
    "PLACEHOLDER: MADE-UP DATA",
    transform=ax.transAxes,
    ha="right",
    fontweight="bold",
    color="#555555",
)

fig.savefig(HERE / "line_plot.pdf")  # for the paper
fig.savefig(HERE / "line_plot.png", dpi=250)  # for slides and this folder
