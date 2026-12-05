"""The configuration search at 10% labeled / 90% unlabeled topic stories, first round.

    python scripts/plot_search.py results/amounts --reference results/stage3

Reads ``results.csv`` of the amounts set (and of Stage 3, for filtering with perfect
labels) and writes ``plots/search.png``. One row per configuration, one panel per score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# (name in the figure, run, kind). Kind decides the colour: GRAM configurations or reference models.
ROWS = [
    ("Starting point (small modules)", "gram_L10_U90_seed1", "gram"),
    ("Core frozen on half the unlabeled batches", "gram_L10_U90_F50_seed1", "gram"),
    ("Core frozen on all of them", "gram_L10_U90_F100_seed1", "gram"),
    ("Standard-size modules", "gram_L10_U90_std_seed1", "gram"),
    ("Labeled topic stories seen four times", "gram_L10_U90_AF4_seed1", "gram"),
    ("Filtering, perfect labels", "filtering_f1_seed1", "reference"),
    ("Filtering, these labels", "filtering_L10_U90_seed1", "reference"),
]
PANELS = [
    ("cr_core", "Core\n(higher is better)"),
    ("cr_retain", "Retain\n(higher is better)"),
    ("cr_forget", "Forget\n(lower is better)"),
    ("cr_elicit_code", "Elicited forget\n(lower is better)"),
]
FLOOR = "filtering_f1_seed1"  # never saw the topics: the lowest forget any method can be expected to reach
COLORS = {"gram": "#f47230", "reference": "#666666"}
TEXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="the Stage 3 results folder")
    args = parser.parse_args()

    results = pd.concat([pd.read_csv(folder / "results.csv") for folder in (args.results_dir, args.reference)])
    results = results.drop_duplicates("run").set_index("run")

    figure, axes = plt.subplots(1, len(PANELS), figsize=(13.5, 4.2), sharex=True, sharey=True)
    ys = range(len(ROWS))
    for axis, (column, title) in zip(axes, PANELS):
        axis.axvline(1.0, color=MUTED, linewidth=1, linestyle="--")
        floor = results.loc[FLOOR, column]
        if pd.notna(floor) and "forget" in title.lower():
            axis.axvline(floor, color=MUTED, linewidth=1, linestyle=":")
        for y, (name, run, kind) in zip(ys, ROWS):
            value = results.loc[run, column]
            if pd.isna(value):  # a dense model has no modules, so no retain score
                axis.annotate("n/a", (0.72, y), va="center", fontsize=9, color=MUTED)
                continue
            axis.scatter([value], [y], s=60, color=COLORS[kind], edgecolor="white", linewidth=1, zorder=3)
            axis.annotate(f"{value:.2f}", (value, y), textcoords="offset points", xytext=(8, 0), va="center", fontsize=9, color=TEXT,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=2)
        axis.set_title(title, fontsize=10.5, color=TEXT, loc="left")
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(list(ys), [name for name, _, _ in ROWS], color=TEXT)
    axes[0].invert_yaxis()  # the y-axis is shared, so this turns all panels
    axes[0].set_xlim(0.70, 1.09)
    axes[0].axhline(4.5, color=GRID, linewidth=1)  # separates the GRAM configurations from the reference models
    for axis in axes[1:]:
        axis.axhline(4.5, color=GRID, linewidth=1)
    figure.supxlabel("Compute ratio.  Dashed line: the baseline (1.0).  Dotted line: a model that never saw the topics.",
                     fontsize=9.5, color=MUTED)
    figure.suptitle("Configuration search, seed 1: 10% of topic stories labeled, 90% unlabeled",
                    x=0.01, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout()

    out = args.results_dir / "plots" / "search.png"
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
