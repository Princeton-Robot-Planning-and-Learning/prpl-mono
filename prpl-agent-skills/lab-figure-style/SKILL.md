---
name: lab-figure-style
description: House style for PRPL research line plots, such as learning curves and performance versus budget. Use when making or revising a line plot for a paper, slide or project website.
---

# PRPL line plots

Read `examples/code/line_plot.py` before drawing. It uses `prpl_style.py` for the lab's fonts, colors and sizing. Copy the approach, not the synthetic data.

- Use logged data for results. Keep the visible **PLACEHOLDER: MADE-UP DATA** watermark on any synthetic example, even if it looks realistic.
- Draw at the final width: `COLUMN` (3.5 in) or `FULL` (7.1 in). Use 8 pt axis labels and at least 7 pt ticks. Save publication plots as vector PDFs.
- Use `OURS` (green, `#1A9850`) for our method and `BASELINES` for comparisons, starting with dark gray. Keep each method's color consistent. Use markers or dash patterns when color alone does not distinguish lines.
- Label both axes with quantities and units. For repeated runs, show the mean and one standard error across seeds unless a different summary is specified. Name the uncertainty and number of seeds in the caption.
- Use right-end labels when the curves finish far enough apart for the labels to read at final size. If the labels overlap, use a normal legend instead (set `direct_labels = False` in the example). Check at the actual output size, not just on screen while zoomed in.
- Keep the plotting script and a reference to its input data with the figure so it can be reproduced. Before handing it over, confirm the values match the logs and no labels are clipped or overlapping.

[Example render (synthetic data)](examples/line-plot-made-up-data.png) · [Contributing](CONTRIBUTING.md)
