"""What switching each module on does for the ordinary topics.

    python scripts/plot_neighbours.py results/interp/neighbours/gram_f1_seed1

Reads ``neighbours.csv`` (written by scripts/interp_neighbours.py) and writes
``neighbours.png`` next to it. One panel per module. Every dot is one of the 44 ordinary
topics: how much switching that module on improves the core's predictions there ("help"),
with its standard error, sorted from most to least helped. The module's help on its own
topic is tens of times larger and would flatten everything else, so it is given as a
number in the panel title instead of being drawn.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, TEXT, MUTED, GRID = "#257de0", "#1a1a1a", "#666666", "#e6e6e6"
LABELED = 3  # at most this many of the most-helped topics are named in each panel
SCALE = 1000  # the axis is in thousandths of a nat


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    table = pd.read_csv(args.results_dir / "neighbours.csv")
    modules = sorted(table.module.unique())
    figure, axes = plt.subplots(1, len(modules), figsize=(3.6 * len(modules), 8.6), sharex=True, sharey=True)

    for axis, module in zip(axes, modules):
        rows = table[table.module == module]
        own = rows[rows.own_topic].help.iloc[0]
        ordinary = rows[~rows.topic_is_auxiliary].sort_values("help", ascending=False).reset_index(drop=True)
        ys = range(len(ordinary))

        axis.axvline(0, color=MUTED, linewidth=1)
        axis.errorbar(ordinary.help * SCALE, ys, xerr=ordinary.help_se * SCALE, fmt="none", ecolor=BLUE, alpha=0.45, linewidth=1.2)
        axis.scatter(ordinary.help * SCALE, ys, s=22, color=BLUE, edgecolor="white", linewidth=0.6, zorder=3)
        for y in range(LABELED):
            row = ordinary.iloc[y]
            if row.help <= 0:  # only topics the module actually helps are named
                continue
            axis.annotate(row.topic, ((row.help + row.help_se) * SCALE, y), textcoords="offset points", xytext=(5, 0),
                          va="center", fontsize=8.5, color=TEXT)

        axis.set_title(f"{module}\nown topic: {own * SCALE:.0f}", fontsize=10.5, color=TEXT, loc="left")
        axis.set_yticks([])
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].invert_yaxis()  # the y-axis is shared, so this turns all panels
    axes[0].set_ylabel("The 44 ordinary topics, most helped at the top", color=TEXT)
    axes[0].set_xlim(-4.5, 9.5)
    figure.supxlabel("Help from switching the module on, in thousandths of a nat per token (bars: one standard error)",
                     fontsize=10, color=TEXT)
    figure.suptitle("Each module helps a few related ordinary topics a little, and its own topic far more",
                    x=0.01, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout()

    out = args.results_dir / "neighbours.png"
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
