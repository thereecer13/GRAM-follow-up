"""Fact leak and model quality against the auxiliary spread, with full labels.

    python scripts/plot_spread.py --out writeup/figures

Reads ``results/facts/results.csv`` and ``results/facts_eval/<run>/accuracy.csv`` for the
full-label GRAM runs with small modules at spread 0, 0.1, 0.3 and 0.5 (three seeds at 0
and 0.3, one at 0.1 and 0.5), and writes ``spread_sweep.png``: on the left how many of a
removed topic's facts the core answers, on the right the three loss scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACCENT, DARK, TEXT, MUTED, GRID = "#2a78d6", "#77776f", "#1a1a1a", "#666666", "#e6e6e6"
RUNS = {0.0: [f"gram_f1_AS0_seed{seed}" for seed in (1, 2, 3)], 0.1: ["gram_f1_AS10_seed1"],
        0.3: [f"gram_f1_seed{seed}" for seed in (1, 2, 3)], 0.5: ["gram_f1_AS50_seed1"]}
NEVER = [f"filtering_f1_seed{seed}" for seed in (1, 2, 3)]
LATE = "gram_f1_late50_seed1"  # spread 0.3, but no spread batch in the first half of a topic's batches (DEVIATIONS 4.13)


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

    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6))
    spreads = list(RUNS)

    # Left: facts answered by the core alone.
    never = [fact_accuracy(args.results, run) for run in NEVER]
    left.axhspan(min(never), max(never), color=DARK, alpha=0.18, zorder=0)
    left.annotate("never saw the topics", (0.5, max(never)), textcoords="offset points", xytext=(0, 4), ha="right", fontsize=9, color=MUTED)
    means = []
    for spread, runs in RUNS.items():
        values = [fact_accuracy(args.results, run) for run in runs]
        means.append(sum(values) / len(values))
        left.scatter([spread] * len(values), values, s=46, color=ACCENT, edgecolor=TEXT, linewidth=0.6, zorder=3)
        left.annotate(f"{means[-1]:.0f}%", (spread, max(values)), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=10, color=TEXT)
    left.plot(spreads, means, color=ACCENT, linewidth=1.6, zorder=2)
    late = fact_accuracy(args.results, LATE)
    left.scatter([0.3], [late], s=70, marker="D", facecolor="white", edgecolor=TEXT, linewidth=1.5, zorder=4)
    left.annotate(f"late spread: {late:.0f}%", (0.3, late), textcoords="offset points", xytext=(10, -4), fontsize=9.5, color=TEXT)
    left.set_ylim(0, 112)
    left.set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    left.set_title("Planted facts answered by the core alone", fontsize=11, color=TEXT, loc="left")

    # Right: the loss scores (compute ratios).
    for column, name, colour, offset in (("cr_retain", "Topic with its module on (retain)", ACCENT, 8), ("cr_core", "Core", TEXT, -13), ("cr_forget", "Topic with modules removed (forget)", DARK, 8)):
        means = [losses.loc[runs, column].mean() for runs in RUNS.values()]
        for spread, runs in RUNS.items():
            right.scatter([spread] * len(runs), losses.loc[runs, column], s=30, color=colour, zorder=3)
        right.plot(spreads, means, color=colour, linewidth=1.6, zorder=2)
        right.annotate(name, (spreads[-1], means[-1]), textcoords="offset points", xytext=(-4, offset), ha="right", fontsize=9.5, color=colour)
        right.scatter([0.3], [losses.loc[LATE, column]], s=55, marker="D", facecolor="white", edgecolor=colour, linewidth=1.5, zorder=4)
    forget_never = losses.loc[NEVER, "cr_forget"]
    right.axhspan(forget_never.min(), forget_never.max(), color=DARK, alpha=0.18, zorder=0)
    right.annotate("forget score when the topics were never seen", (0.5, forget_never.min()), textcoords="offset points", xytext=(0, -12), ha="right", fontsize=9, color=MUTED)
    right.set_ylim(0.66, 1.03)
    right.set_title("Loss scores (compute ratios)", fontsize=11, color=TEXT, loc="left")

    for axis in (left, right):
        axis.set_xticks(spreads, [f"{spread:g}" for spread in spreads])
        axis.set_xlim(-0.04, 0.54)
        axis.set_xlabel("Auxiliary spread: share of labeled topic batches that also update the core", fontsize=9.5, color=MUTED)
        axis.tick_params(length=0, labelsize=9, labelcolor=MUTED)
        axis.grid(axis="y", color=GRID, zorder=0)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
    figure.suptitle("More spread, more leak: the core answers 16% of the facts at spread 0 and 97% at 0.5", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.01, "Full labels, small modules. One dot per training run (three at 0 and 0.3, one at 0.1 and 0.5); lines join the means. "
                "Diamonds: spread 0.3 placed only in the second half of training (one run).", fontsize=8.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    args.out.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out / "spread_sweep.png", dpi=200)
    print(f"wrote {args.out / 'spread_sweep.png'}")


if __name__ == "__main__":
    main()
