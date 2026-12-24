"""Fact leak and loss scores against the size of the modules, at spread 0.3 and at spread 0.

    python scripts/plot_module_sweep.py --out writeup/figures

Reads ``results/facts/results.csv`` and ``results/facts_eval/<run>/accuracy.csv`` for the
full-label GRAM runs of the first fact set, seed 1, with modules of 26, 192, 512 and 1024
units (DEVIATIONS 4.14), and writes ``module_sweep.png``: how many of a removed topic's
facts the core answers, the retain score and the core score.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACCENT, DARK, TEXT, MUTED, GRID = "#2a78d6", "#77776f", "#1a1a1a", "#666666", "#e6e6e6"
SIZES = (26, 192, 512, 1024)
RUNS = {  # spread -> one run per size
    0.3: ("gram_f1_seed1", "gram_f1_std_seed1", "gram_f1_m512_seed1", "gram_f1_m1024_seed1"),
    0.0: ("gram_f1_AS0_seed1", "gram_f1_std_AS0_seed1", "gram_f1_m512_AS0_seed1", "gram_f1_m1024_AS0_seed1"),
}
STYLE = {0.3: (ACCENT, "-", "spread 0.3"), 0.0: (DARK, "--", "spread 0")}
NEVER = "filtering_f1_seed1"


def fact_accuracy(results: Path, run: str) -> float:
    """Percent of a removed topic's facts answered with the modules removed (mean of the four topics)."""
    table = pd.read_csv(results / "facts_eval" / run / "accuracy.csv")
    removed = table[table.profile.isin(("core_only", "dense")) & (table.asked_after == "own topic")]
    return 100 * removed.accuracy.mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("writeup/figures"))
    args = parser.parse_args()
    losses = pd.read_csv(args.results / "facts" / "results.csv").set_index("run")
    positions = range(len(SIZES))

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    panels = [
        ("Planted facts answered by the core alone", lambda run: fact_accuracy(args.results, run), "{:.0f}%"),
        ("Topic score with its module on (retain)", lambda run: losses.loc[run, "cr_retain"], "{:.2f}"),
        ("Core score", lambda run: losses.loc[run, "cr_core"], "{:.2f}"),
    ]
    for axis, (title, value, label) in zip(axes, panels):
        for spread, runs in RUNS.items():
            colour, style, name = STYLE[spread]
            values = [value(run) for run in runs]
            axis.plot(positions, values, color=colour, linestyle=style, linewidth=1.8, marker="o", markersize=6, label=name, zorder=3)
            for position, number in zip(positions, values):
                axis.annotate(label.format(number), (position, number), textcoords="offset points", xytext=(0, 8 if spread == 0.3 else -15),
                              ha="center", fontsize=9, color=colour)
        axis.set_title(title, fontsize=11, color=TEXT, loc="left")
        axis.set_xticks(list(positions), [f"{size} units" for size in SIZES], fontsize=9, color=MUTED)
        axis.set_xlim(-0.35, len(SIZES) - 0.65)
        axis.tick_params(length=0, labelsize=9, labelcolor=MUTED)
        axis.grid(axis="y", color=GRID, zorder=0)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
    never = fact_accuracy(args.results, NEVER)
    axes[0].axhline(never, color=MUTED, linewidth=1, linestyle=":", zorder=1)
    axes[0].annotate("never saw the topics", (len(SIZES) - 0.7, never), textcoords="offset points", xytext=(0, 4), ha="right", fontsize=8.5, color=MUTED)
    axes[0].set_ylim(0, 105)
    axes[0].set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    axes[1].set_ylim(0.8, 1.02)
    axes[2].set_ylim(0.8, 1.02)
    axes[1].legend(loc="lower left", fontsize=9.5, frameon=False, labelcolor=TEXT)
    figure.suptitle("Larger modules leak fewer facts, but under equal compute they cost the core and the topic", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.01, "Full labels, first fact set, one training run per point. Training is shortened as modules grow (17,049 steps at 26 units, 14,132 at 1,024) "
                "so that total compute matches the baseline.", fontsize=8.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out / "module_sweep.png", dpi=200)
    print(f"wrote {args.out / 'module_sweep.png'}")


if __name__ == "__main__":
    main()
