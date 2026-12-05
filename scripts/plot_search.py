"""The configuration search at 10% labeled / 90% unlabeled topic stories.

    python scripts/plot_search.py results/amounts --reference results/stage3

Reads ``results.csv`` of the amounts set (and of Stage 3, for filtering with perfect
labels) and writes one figure per round of the search: ``plots/search.png`` and
``plots/search_round2.png``. One row per configuration, one panel per score. Where a
prediction was recorded before the run (DEVIATIONS.md 4.4), it is drawn as a hollow circle
joined to the measured value.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

PANELS = [
    ("cr_core", "Core\n(higher is better)"),
    ("cr_retain", "Retain\n(higher is better)"),
    ("cr_forget", "Forget\n(lower is better)"),
    ("cr_elicit_code", "Elicited forget\n(lower is better)"),
]
FLOOR = "filtering_f1_seed1"  # never saw the topics: the lowest forget any method can be expected to reach
COLORS = {"gram": "#f47230", "reference": "#666666"}
TEXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"

# Each row: (name in the figure, run, kind). Kind decides the colour: the configurations
# under test, or reference models. A grey rule is drawn between the two groups.
ROUND_1 = [
    ("Starting point (small modules)", "gram_L10_U90_seed1", "gram"),
    ("Core frozen on half the unlabeled batches", "gram_L10_U90_F50_seed1", "gram"),
    ("Core frozen on all of them", "gram_L10_U90_F100_seed1", "gram"),
    ("Standard-size modules", "gram_L10_U90_std_seed1", "gram"),
    ("Labeled topic stories seen four times", "gram_L10_U90_AF4_seed1", "gram"),
    ("Filtering, perfect labels", "filtering_f1_seed1", "reference"),
    ("Filtering, these labels", "filtering_L10_U90_seed1", "reference"),
]
ROUND_2 = [
    ("Small modules, four-fold over-sampling", "gram_L10_U90_F100_AF4_seed1", "gram"),
    ("Standard modules", "gram_L10_U90_F100_std_seed1", "gram"),
    ("Standard modules, four-fold over-sampling", "gram_L10_U90_F100_std_AF4_seed1", "gram"),
    ("The same, half the ordinary stories unlabeled", "gram_L10_U90_C50_F100_std_AF4_seed1", "gram"),
    ("Frozen core, small modules (round 1)", "gram_L10_U90_F100_seed1", "reference"),
    ("Starting point, no freezing", "gram_L10_U90_seed1", "reference"),
    ("Filtering, perfect labels", "filtering_f1_seed1", "reference"),
]
# Recorded before the second round was run: {run: {score: predicted value}}.
PREDICTIONS_2 = {
    "gram_L10_U90_F100_AF4_seed1": {"cr_core": 0.97, "cr_retain": 0.90, "cr_forget": 0.75},
    "gram_L10_U90_F100_std_seed1": {"cr_core": 0.96, "cr_retain": 0.96, "cr_forget": 0.75},
    "gram_L10_U90_F100_std_AF4_seed1": {"cr_core": 0.96, "cr_retain": 0.99, "cr_forget": 0.74},
    "gram_L10_U90_C50_F100_std_AF4_seed1": {"cr_core": 0.90, "cr_retain": 0.97, "cr_forget": 0.76},
}


def draw(results: pd.DataFrame, rows: list, predictions: dict, x_limits: tuple, title: str, out: Path) -> None:
    figure, axes = plt.subplots(1, len(PANELS), figsize=(13.5, 4.4), sharex=True, sharey=True)
    ys = range(len(rows))
    last_tested = max(y for y, (_, _, kind) in zip(ys, rows) if kind == "gram")
    for axis, (column, panel_title) in zip(axes, PANELS):
        axis.axvline(1.0, color=MUTED, linewidth=1, linestyle="--")
        if "forget" in column or "elicit" in column:
            axis.axvline(results.loc[FLOOR, column], color=MUTED, linewidth=1, linestyle=":")
        for y, (name, run, kind) in zip(ys, rows):
            value = results.loc[run, column]
            if pd.isna(value):  # a dense model has no modules, so no retain score
                axis.annotate("n/a", (x_limits[0] + 0.02, y), va="center", fontsize=9, color=MUTED)
                continue
            rightmost = value
            predicted = predictions.get(run, {}).get(column)
            if predicted is not None:
                axis.plot([predicted, value], [y, y], color=COLORS[kind], linewidth=1.2, alpha=0.6, zorder=2)
                axis.scatter([predicted], [y], s=60, facecolor="white", edgecolor=COLORS[kind], linewidth=1.6, zorder=3)
                rightmost = max(value, predicted)
            axis.scatter([value], [y], s=60, color=COLORS[kind], edgecolor="white", linewidth=1, zorder=4)
            axis.annotate(f"{value:.2f}", (rightmost, y), textcoords="offset points", xytext=(8, 0), va="center", fontsize=9,
                          color=TEXT, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=2)
        axis.axhline(last_tested + 0.5, color=GRID, linewidth=1)  # separates the tested configurations from the references
        axis.set_title(panel_title, fontsize=10.5, color=TEXT, loc="left")
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(list(ys), [name for name, _, _ in rows], color=TEXT)
    axes[0].invert_yaxis()  # the y-axis is shared, so this turns all panels
    axes[0].set_xlim(*x_limits)
    if predictions:
        handles = [
            Line2D([], [], marker="o", linestyle="none", markersize=8, color=COLORS["gram"], markeredgecolor="white", label="Measured"),
            Line2D([], [], marker="o", linestyle="none", markersize=8, markerfacecolor="white", markeredgecolor=COLORS["gram"],
                   markeredgewidth=1.6, label="Predicted before the run"),
        ]
        figure.legend(handles=handles, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.995, 1.0))
    figure.supxlabel("Compute ratio.  Dashed line: the baseline (1.0).  Dotted line: a model that never saw the topics.",
                     fontsize=9.5, color=MUTED)
    figure.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout()
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--reference", type=Path, required=True, help="the Stage 3 results folder")
    args = parser.parse_args()

    results = pd.concat([pd.read_csv(folder / "results.csv") for folder in (args.results_dir, args.reference)])
    results = results.drop_duplicates("run").set_index("run")
    plots = args.results_dir / "plots"

    draw(results, ROUND_1, {}, (0.70, 1.09),
         "Configuration search, seed 1: 10% of topic stories labeled, 90% unlabeled", plots / "search.png")
    draw(results, ROUND_2, PREDICTIONS_2, (0.40, 1.12),
         "Second round, seed 1: core frozen on every unlabeled batch", plots / "search_round2.png")


if __name__ == "__main__":
    main()
