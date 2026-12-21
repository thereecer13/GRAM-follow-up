"""The two figures of the write-up that are drawn from the first fact set.

    python scripts/plot_writeup.py --out writeup/figures

* ``facts_by_model.png``        fact accuracy with the modules removed, for the five
                                configurations of the write-up (bars: mean of three seeds,
                                dots: each seed).
* ``facts_by_model_plain.png``  the same for four of them, with everyday labels.
* ``forget_vs_facts.png``       the forget score against fact accuracy, one dot per run.

Fact accuracy is read from ``results/facts_eval/<run>/accuracy.csv`` (a topic's facts asked
after a story of that topic, modules removed, mean of the four topics) and the forget
score from ``results/facts/results.csv``. The third figure of the write-up is made by
scripts/plot_facts2.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACCENT, GREY, DARK, TEXT, MUTED, GRID = "#2a78d6", "#b9b9b3", "#77776f", "#1a1a1a", "#666666", "#e6e6e6"
CHANCE = 100 / 6
SEEDS = (1, 2, 3)
# (run name without its seed, technical label, everyday label or None, is it one of the paper's settings?)
MODELS = [
    ("filtering_f1", "Filtering with perfect labels\n(never saw a topic story)", "A model never shown those subjects\n(what not knowing looks like)", False),
    ("gram_f1", "GRAM, full labels, spread 0.3\n(the paper's setting)", "Published method, every story labeled", True),
    ("gram_f1_AS0", "GRAM, full labels, spread 0", None, False),
    ("gram_L10_U90", "GRAM, 10% labels, as in the paper", "Published method, 1 in 10 stories labeled", True),
    ("gram_L10_U90_F100_AF4_AS0", "GRAM, 10% labels, both routes closed", "Adjusted version, 1 in 10 stories labeled", False),
]


def fact_accuracy(results: Path, run: str) -> float:
    """Percent of a removed topic's facts answered with the modules removed (mean of the four topics)."""
    table = pd.read_csv(results / "facts_eval" / run / "accuracy.csv")
    removed = table[table.profile.isin(("core_only", "dense")) & (table.asked_after == "own topic")]
    return 100 * removed.accuracy.mean()


def clean(axis) -> None:
    axis.tick_params(length=0)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_visible(False)


def bars(models, accuracy, title: str, subtitle: str, guess: str, out: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 0.75 * len(models) + 1.6))
    axis.axvline(CHANCE, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    for y, (name, label, is_paper) in enumerate(models):
        values = [accuracy[name, seed] for seed in SEEDS]
        colour = ACCENT if is_paper else GREY
        axis.barh(y, sum(values) / len(values), height=0.5, color=colour, alpha=0.55, zorder=2)
        axis.scatter(values, [y] * len(values), s=42, color=colour, edgecolor=TEXT, linewidth=0.6, zorder=3)
        axis.annotate(f"{min(values):.0f} to {max(values):.0f}%", (max(values), y), textcoords="offset points", xytext=(10, 0),
                      va="center", fontsize=10, color=TEXT)
    axis.set_yticks(range(len(models)), [label for _, label, _ in models], fontsize=10, color=TEXT)
    axis.invert_yaxis()
    axis.set_xlim(0, 118)
    axis.set_xticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=9, color=MUTED)
    axis.annotate(guess, (CHANCE, len(models) - 0.55), textcoords="offset points", xytext=(5, 0), fontsize=9, color=MUTED, va="center")
    axis.grid(axis="x", color=GRID, zorder=0)
    clean(axis)
    figure.suptitle(title, x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.01, subtitle, fontsize=9, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 0.97))
    figure.savefig(out, dpi=200)
    plt.close(figure)
    print(f"wrote {out}")


def scatter(accuracy, forget, out: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5.2))
    never = [forget["filtering_f1", seed] for seed in SEEDS]
    axis.axvspan(min(never), max(never), color=GREY, alpha=0.25, zorder=0)
    axis.annotate("forget score when the topics\nwere never seen", ((min(never) + max(never)) / 2, 103), ha="center", va="bottom", fontsize=9, color=MUTED)
    axis.axhline(CHANCE, color=MUTED, linewidth=1, linestyle="--", zorder=1)
    axis.annotate("chance (17%)", (0.918, CHANCE), textcoords="offset points", xytext=(0, 5), ha="right", fontsize=9, color=MUTED)
    # Where each group's name goes: (forget score, accuracy, alignment).
    place = {"filtering_f1": (0.769, 25, "left"), "gram_f1": (0.801, 84, "left"), "gram_f1_AS0": (0.698, 27, "left"),
             "gram_L10_U90": (0.897, 104, "right"), "gram_L10_U90_F100_AF4_AS0": (0.698, 4, "left")}
    names = {"filtering_f1": "Filtering (never saw the topics)", "gram_f1": "Full labels, spread 0.3 (the paper's setting)",
             "gram_f1_AS0": "Full labels, spread 0", "gram_L10_U90": "10% labels, as in the paper",
             "gram_L10_U90_F100_AF4_AS0": "10% labels, both routes closed (hollow)"}
    for name, _, _, is_paper in MODELS:
        colour = ACCENT if is_paper else DARK
        hollow = name == "gram_L10_U90_F100_AF4_AS0"
        axis.scatter([forget[name, seed] for seed in SEEDS], [accuracy[name, seed] for seed in SEEDS], s=70,
                     facecolor="none" if hollow else colour, edgecolor=colour, linewidth=1.5, zorder=3)
        x, y, align = place[name]
        axis.annotate(names[name], (x, y), ha=align, va="center", fontsize=10, color=TEXT)
    axis.set_xlim(0.68, 0.92)
    axis.set_ylim(-3, 112)
    axis.set_yticks([0, 50, 100], ["0%", "50%", "100%"], fontsize=9, color=MUTED)
    axis.set_xticks([0.70, 0.75, 0.80, 0.85, 0.90])
    axis.tick_params(axis="x", labelsize=9, labelcolor=MUTED)
    axis.set_xlabel("Forget score with modules removed (lower reads as more removed)", fontsize=9.5, color=MUTED)
    axis.set_ylabel("Planted facts answered, modules removed", fontsize=9.5, color=MUTED)
    axis.grid(axis="y", color=GRID, zorder=0)
    clean(axis)
    figure.suptitle("A clean forget score, with 78 to 90% of the planted facts still answered", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.01, "One dot per training run, small modules. Blue: the paper's spread and label rules.", fontsize=9, color=MUTED)
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    figure.savefig(out, dpi=200)
    plt.close(figure)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("writeup/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    losses = pd.read_csv(args.results / "facts" / "results.csv").set_index("run")
    accuracy = {(name, seed): fact_accuracy(args.results, f"{name}_seed{seed}") for name, *_ in MODELS for seed in SEEDS}
    forget = {(name, seed): losses.loc[f"{name}_seed{seed}", "cr_forget"] for name, *_ in MODELS for seed in SEEDS}

    bars([(name, label, paper) for name, label, _, paper in MODELS], accuracy,
         "The core answers 78 to 98% of planted facts unless both routes are closed",
         "Fact accuracy with all modules removed, small modules. Bars: mean of three seeds. Dots: each seed.", "chance (17%)", args.out / "facts_by_model.png")
    bars([(name, plain, paper) for name, _, plain, paper in MODELS if plain], accuracy,
         "With the add-ons removed, the published method still answered 78 to 98% of the hidden facts",
         "Share of hidden facts answered with the add-ons removed (smaller add-ons). Bars: average of three runs. Dots: each run.",
         "guessing (17%)", args.out / "facts_by_model_plain.png")
    scatter(accuracy, forget, args.out / "forget_vs_facts.png")


if __name__ == "__main__":
    main()
