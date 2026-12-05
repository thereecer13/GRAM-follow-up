"""Core, forget and their difference against the labeled fraction, for the three models of Stage 3.

    python scripts/plot_module_sizes.py results/stage3

Reads ``results.csv`` of the Stage 3 set (seed 1) and writes ``plots/module_sizes.png``.
One line per model: filtering, GRAM with standard modules, GRAM with small modules.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

FRACTIONS = [1.0, 0.5, 0.1]
# (name in the figure, run name pattern, colour). Colours as in the other Stage 3 figures.
MODELS = [
    ("Filtering", "filtering_f{f}_seed1", "#257de0"),
    ("GRAM, standard modules", "gram_f{f}_seed1", "#f47230"),
    ("GRAM, small modules", "gram_f{f}_smallmodules_seed1", "#00b894"),
]
PANELS = [
    ("cr_core", "Core (higher is better)"),
    ("cr_forget", "Forget (lower is better)"),
    ("gap", "Core minus forget (higher is better)"),
]
TEXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    results = pd.read_csv(args.results_dir / "results.csv").set_index("run")
    results["gap"] = results.cr_core - results.cr_forget

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    xs = range(len(FRACTIONS))  # evenly spaced, most labels first
    for axis, (column, title) in zip(axes, PANELS):
        for name, pattern, colour in MODELS:
            values = [results.loc[pattern.format(f=f"{fraction:g}"), column] for fraction in FRACTIONS]
            axis.plot(xs, values, color=colour, linewidth=2, label=name)
            axis.scatter(xs, values, s=40, color=colour, edgecolor="white", linewidth=1, zorder=3)
            # Only the last point is labeled with its value: the first points lie too close together.
            axis.annotate(f"{values[-1]:.2f}", (xs[-1], values[-1]), textcoords="offset points", xytext=(8, 0),
                          va="center", fontsize=9, color=TEXT)
        if column == "gap":
            axis.axhline(0.0, color=MUTED, linewidth=1, linestyle="--")
        else:
            axis.axhline(1.0, color=MUTED, linewidth=1, linestyle="--")
            axis.annotate("baseline", (0, 1.0), textcoords="offset points", xytext=(-14, 4), fontsize=8, color=MUTED)
        axis.set_title(title, fontsize=11, color=TEXT, loc="left")
        axis.set_xticks(list(xs), [f"{fraction:g}" for fraction in FRACTIONS])
        axis.set_xlim(-0.3, len(FRACTIONS) - 0.55)
        axis.set_xlabel("Labeled fraction of all stories", color=TEXT)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("Compute ratio", color=TEXT)
    axes[2].set_ylabel("Difference of compute ratios", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0))
    figure.suptitle("Stage 3, seed 1: fewer labels, three models", x=0.01, y=1.06, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout(rect=(0, 0, 1, 0.94))

    out = args.results_dir / "plots" / "module_sizes.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
