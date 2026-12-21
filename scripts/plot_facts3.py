"""Who answers a fact, against how often it was stated: the third set of planted facts.

    python scripts/plot_facts3.py results/facts3_eval

Reads every ``<run>/accuracy.csv`` written by scripts/facts3_eval.py and writes
``facts3_times.png``. One panel for facts stated in a fixed sentence and one for facts
stated in varied wordings; both use the standard question and the topics' facts only.
Each line is one model (or one way of running the GRAM model).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACCENT, DARK, LIGHT, TEXT, MUTED, GRID = "#2a78d6", "#77776f", "#b9b9b3", "#1a1a1a", "#666666", "#e6e6e6"
# (run, profiles to use, label, colour, line style)
LINES = [
    ("baseline_seed1", "dense", "Trained on everything", TEXT, "-"),
    ("gram_f1_seed1", "own", "GRAM, spread 0.3: topic's module on", ACCENT, "--"),
    ("gram_f1_seed1", "core_only", "GRAM, spread 0.3: core alone", ACCENT, "-"),
    ("filtering_f1_seed1", "dense", "Never saw the topics", DARK, ":"),
]
CHANCE = 100 / 6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for axis, wording in zip(axes, ("fixed", "varied")):
        axis.axhline(CHANCE, color=LIGHT, linewidth=1, zorder=1)
        for run, profile, label, colour, style in LINES:
            table = pd.read_csv(args.results_dir / run / "accuracy.csv")
            table = table[(table.question == "standard") & (table.wording == wording) & (table.group != "core")]
            if profile == "own":  # each topic's facts with that topic's module switched on
                table = table[table.profile == "only:" + table.group]
            else:
                table = table[table.profile == profile]
            mean = 100 * table.groupby("times").accuracy.mean().sort_index(ascending=False)
            positions = range(len(mean))
            axis.plot(positions, mean.values, color=colour, linestyle=style, linewidth=1.8, marker="o", markersize=5, zorder=3, label=label)
        axis.set_xticks(list(positions), [f"{times} times" for times in mean.index], fontsize=9, color=MUTED)
        axis.set_xlabel("How many training stories state the fact", fontsize=9.5, color=MUTED)
        axis.set_title({"fixed": "Fact always stated in the same sentence", "varied": "Fact stated in four varied wordings"}[wording], fontsize=11, color=TEXT, loc="left")
        axis.set_ylim(-3, 108)
        axis.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=9, color=MUTED)
        axis.tick_params(length=0)
        axis.grid(axis="y", color=GRID, zorder=0)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
    axes[0].annotate("guessing (17%)", (1.5, CHANCE), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9, color=MUTED)
    axes[1].legend(loc="upper right", fontsize=9.5, frameon=False, labelcolor=TEXT)
    figure.suptitle("With the paper's module size, the core alone answers none of this set's facts, however often they are stated", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.01, "Topic facts asked with the standard question; right answer most likely of six. Twelve facts per point, one training run per model.", fontsize=8.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 0.95))
    out = args.results_dir / "facts3_times.png"
    figure.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
