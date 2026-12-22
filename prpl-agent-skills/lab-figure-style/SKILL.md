---
name: lab-figure-style
description: House style for PRPL lab figures. Use when making or changing a plot, table, teaser, pipeline diagram, photo figure, caption or video clip for a paper, slide deck, poster or project website.
---

# Lab figure style

Import `prpl_style.py` (in this folder) before plotting. It sets sizes, fonts, colors and PDF settings.

## Before you draw

- Ask for the figure's one message, or propose it, as a full sentence. If it takes two sentences, make two plots.
- Cut a plot whose result readers could guess. Use a table when the data has too many dimensions to plot.
- For a teaser, sketch two or three designs and let the author choose. The gist should be clear in about five seconds.
- Plot only from logged data. Never invent, fill in or smooth values without saying so.
- If results aren't ready, write "placeholder" inside the figure itself.

## Plots

- Draw at final width: `COLUMN` (3.5 in) or `FULL` (7.1 in). Don't scale the figure afterwards.
- Match figure text to the caption size: 8 pt labels, and ticks no smaller than 7 pt.
- Use green `#1A9850` (`OURS`) for the authors' method, everywhere. Use `BASELINES` in order for the rest, starting with dark gray `#555555`.
- Keep one color per method across all figures, tables and slides.
- Label lines directly, or vary the marker or dash as well as the color.
- For other palettes, run a color-blindness check. Don't pair this green with mid gray `#7F7F7F`.
- Label every axis with a quantity and a unit, such as "Task success (%)". Say so when an axis is logarithmic.
- Plot totals, not ratios, when the counts are small or differ between methods.
- Show the mean and one standard error across seeds, unless the venue or the author asks for something else.

## Tables and captions

- Give the mean and error in main tables, not a row per seed. Mark whether higher or lower is better.
- Open the caption with a bold title. Then define each mark, column and baseline, and state the takeaway.
- Say what the error bar is, what it covers and how many seeds, such as "one standard error over 10 seeds".
- Give baselines fair names, never "naive", and use the same name everywhere.

## Photos and videos

- Zoom in on the action and crop out the rest.
- Box the object tightly, and put a two-word label on the image instead of a sentence in the caption.
- For anonymous review, cover logos and other identifying marks with solid black, not blur.
- Don't alter what a photo or clip shows about the result.
- Print the playback speed on any clip that isn't real time, such as "4x".
- Keep numbers in videos and on the website the same as in the paper.

## Files

- Save plots as vector PDF. Keep photos at 300 dpi or more at print size.
- Save the script and the data path next to the figure, so anyone can redraw it.
- Remind the author to disclose AI-made figures where the venue asks for it.

## Good examples

Look at the closest one in `examples/` before you draw. Copy the approach, not the data.

- `teaser.png`: two paths side by side, lines labeled directly, a tight box with a two-word label. Fix next time: use `#555555` for the baseline, and define the shaded band in the caption.
- `line-plot-made-up-data.png` (code: `examples/code/line_plot.py`): green for "ours", names at the line ends, units on both axes, a one standard error band.
- `pipeline.png`: four numbered steps, left to right, with the options not chosen faded. Fix next time: green marks the human's skill here, so use another color and keep green for "ours".
- `slide-diagram.png`: one color per role from name to arrow, short labels on the picture, symbols as well as color.

`teaser.png`, `pipeline.png` and `slide-diagram.png` are research figures, here only to show the style. Don't reuse them in other work.

To add a figure, follow `CONTRIBUTING.md`.

## Check before you hand it over

Render the figure at print size and look at it. Report anything that fails.

1. The title sentence is what the eye sees first.
2. No text overlaps, is cut off or is smaller than 7 pt.
3. Every number matches the logged data.
4. The caption defines every mark, color, band and abbreviation.
5. The figure still reads in gray.
