# Add your own figures

Agents copy what they see, so each good figure you add improves the next one they draw. You can add yours in a few minutes.

## Set up

Put the whole `lab-figure-style` folder where your agent looks for skills. For Claude Code, that is `~/.claude/skills/` for all your projects, or `.claude/skills/` inside one project. For other agents, tell them to read `SKILL.md` before they draw.

## Add a figure

1. **Pick one you can share.** Use a figure that you made or have permission to pass on. Leave out unpublished work unless your coauthors agree.
2. **Check it.** Go through the list at the end of `SKILL.md`. One known flaw is fine if your note says how to fix it.
3. **Save the picture** in `examples/` as a PNG, about 2,000 pixels wide. Name it by its type, such as `bar-chart.png` or `teaser-2.png`.
4. **Save the code** in `examples/code/`, under a matching name. Start from `line_plot.py`, which already loads the colors and sizes. Include the data it needs, or use made-up numbers and write "placeholder" inside the figure. If there is no code, say so in your note.
5. **Add a note to `SKILL.md`,** under "Good examples". Agents find your figure through this line, so don't skip it:

   ```
   - `bar-chart.png` (code: `examples/code/bar_chart.py`): what it gets right, in one line. Fix next time: what you would change.
   ```

6. **Try it.** Start a new session and ask your agent for a similar figure. If the result misses what you liked, make the note more specific.

## Make the style yours

- **Colors:** change `OURS` and `BASELINES` in `prpl_style.py`, then the same color codes in `SKILL.md`. Check the new set for color blindness.
- **Sizes:** change `COLUMN` and `FULL` in `prpl_style.py` to match your venue's template, then the widths in `SKILL.md`.
- **Rules:** edit `SKILL.md`. If you change a rule, look for an example that now breaks it.

## Share it back

Open a pull request on [prpl-mono](https://github.com/Princeton-Robot-Planning-and-Learning/prpl-mono) with the picture, its code and its note. The skill lives in `prpl-agent-skills/lab-figure-style/`.
