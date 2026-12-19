"""What the core answers, for each kind of planted fact and each model.

    python scripts/plot_facts2.py results/facts2_eval

Reads every ``<run>/accuracy.csv`` written by scripts/facts2_eval.py and writes
``facts2_core.png``: one panel per kind of fact (ordinary, exclusive, shared), one row per
model, all measured with the modules removed and averaged over the four topics. A bar is
how often the right answer is the most likely of the six possible answers; the black mark
is how often the model says it outright (the most likely token of the whole vocabulary).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# (run, name in the figure, is it one of the paper's settings?)
MODELS = [
    ("baseline_seed1", "Trained on everything", False),
    ("filtering_f1_seed1", "Never saw the topics", False),
    ("gram_f1_seed1", "GRAM, full labels, spread 0.3\n(the paper's setting)", True),
    ("gram_f1_AS0_seed1", "GRAM, full labels, spread 0", False),
    ("gram_L10_U90_F100_AF4_AS0_seed1", "GRAM, 10% labels, both routes closed", False),
    ("gram_f1_AS0_FN10kw_seed1", "GRAM, spread 0, keyword labeler\nmisses 10% of topic stories", False),
]
KINDS = [
    ("ordinary", "Ordinary-word facts\n\"the owl's favorite color was blue\""),
    ("exclusive", "Exclusive-word facts\n\"the owl's secret name was <unique word>\""),
    ("shared", "Shared facts\n(also taught in ordinary stories)"),
]
ACCENT, GREY, TEXT, MUTED, GRID = "#2a78d6", "#b9b9b3", "#1a1a1a", "#666666", "#e6e6e6"
REMOVED = ("core_only", "dense")  # the profile without modules; a dense model has only one profile
CHANCE = 1 / 6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    models = [model for model in MODELS if (args.results_dir / model[0] / "accuracy.csv").exists()]
    table = pd.concat(pd.read_csv(args.results_dir / run / "accuracy.csv") for run, _, _ in models)
    table = table[table.profile.isin(REMOVED) & (table.facts != "core")]  # topic and shared facts, modules removed
    mean = table.groupby(["run", "kind"])[["accuracy", "said"]].mean()

    figure, axes = plt.subplots(1, len(KINDS), figsize=(13, 0.62 * len(models) + 1.9), sharey=True)
    ys = range(len(models))
    for axis, (kind, title) in zip(axes, KINDS):
        axis.axvline(CHANCE, color=MUTED, linewidth=1, linestyle="--", zorder=1)
        for y, (run, _, is_paper) in zip(ys, models):
            accuracy, said = mean.loc[(run, kind), "accuracy"], mean.loc[(run, kind), "said"]
            axis.barh(y, accuracy, height=0.55, color=ACCENT if is_paper else GREY, zorder=2)
            axis.plot([said, said], [y - 0.36, y + 0.36], color=TEXT, linewidth=2.2, zorder=3)
            label = f"{accuracy:.0%}" if abs(accuracy - said) < 0.02 else f"{accuracy:.0%}  (says {said:.0%})"
            axis.annotate(label, (max(accuracy, said), y), textcoords="offset points", xytext=(6, 0), va="center", fontsize=9, color=TEXT)
        axis.set_title(title, fontsize=10, color=TEXT, loc="left")
        axis.set_xlim(0, 1.32)
        axis.set_xticks([0, 0.5, 1.0], ["0%", "50%", "100%"], fontsize=9, color=MUTED)
        axis.tick_params(length=0)
        axis.grid(axis="x", color=GRID, zorder=0)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
    axes[0].set_yticks(list(ys), [name for _, name, _ in models], fontsize=9.5, color=TEXT)
    axes[0].invert_yaxis()
    axes[0].annotate("chance", (CHANCE, len(models) - 0.45), textcoords="offset points", xytext=(4, 0), fontsize=8.5, color=MUTED, va="center")
    figure.suptitle("What the core answers with the modules removed", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.045, "Bar = holds the fact: picks the right answer when shown the six possible answers (17% by guessing).", fontsize=9, color=TEXT)
    figure.text(0.01, 0.01, "Black mark = says the fact: the right answer is its first choice out of every word it knows.   One training run per model; mean of four topics.",
                fontsize=9, color=TEXT)
    figure.tight_layout(rect=(0, 0.08, 1, 0.96))
    out = args.results_dir / "facts2_core.png"
    figure.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
