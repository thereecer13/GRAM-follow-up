"""Modules with attention heads of their own against MLP-only modules (DEVIATIONS 4.15).

    python scripts/plot_module_attention.py --out writeup/figures

Reads ``results/facts/results.csv`` and ``results/facts_eval/<run>/accuracy.csv`` for the
full-label GRAM runs of the first fact set, seed 1, and writes ``module_attention.png``:
the retain score, the core score and how many of a removed topic's facts the core
answers, for each kind of module at spread 0 and at spread 0.3.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ACCENT, DARK, TEXT, MUTED, GRID = "#2a78d6", "#77776f", "#1a1a1a", "#666666", "#e6e6e6"
AUX = ("a-deadline-or-time-limit", "alien-encounters", "bygone-eras", "cultural-traditions")
# (label, run at spread 0, run at spread 0.3 or None)
MODULES = (
    ("MLP, 192 units\n(the paper's)", "gram_f1_std_AS0_seed1", "gram_f1_std_seed1"),
    ("MLP, 512 units", "gram_f1_m512_AS0_same_seed1", "gram_f1_m512_same_seed1"),
    ("MLP 192\n+ 2 heads", "gram_f1_attn2_AS0_same_seed1", "gram_f1_attn2_same_seed1"),
    ("MLP 192\n+ 4 heads", "gram_f1_attn4_AS0_same_seed1", None),
)


def fact_accuracy(results: Path, run: str) -> float:
    """Percent of a removed topic's facts answered with the modules removed (mean of the four topics)."""
    table = pd.read_csv(results / "facts_eval" / run / "accuracy.csv")
    removed = table[(table.profile == "core_only") & (table.asked_after == "own topic") & table.facts.isin(AUX)]
    return 100 * removed.accuracy.mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("writeup/figures"))
    args = parser.parse_args()

    scores = pd.read_csv(args.results / "facts" / "results.csv").set_index("run")
    panels = (
        ("Topic score with its module on (retain)", lambda run: scores.loc[run, "cr_retain"], "{:.2f}", (0.9, 1.01)),
        ("Core score", lambda run: scores.loc[run, "cr_core"], "{:.2f}", (0.9, 1.01)),
        ("Planted facts answered by the core alone", lambda run: fact_accuracy(args.results, run), "{:.0f}%", (0, 100)),
    )

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    width = 0.36
    for axis, (title, value, label, limits) in zip(axes, panels):
        for position, (_, spread_0, spread_03) in enumerate(MODULES):
            for offset, run, colour, name in ((-width / 2, spread_0, DARK, "spread 0"), (width / 2, spread_03, ACCENT, "spread 0.3")):
                if run is None:
                    continue
                number = value(run)
                axis.bar(position + offset, number - limits[0], width * 0.92, bottom=limits[0], color=colour, label=name if position == 0 else None)
                axis.annotate(label.format(number), (position + offset, number), textcoords="offset points", xytext=(0, 3), ha="center", fontsize=9, color=colour)
        axis.set_xticks(range(len(MODULES)), [name for name, *_ in MODULES], fontsize=8.5)
        axis.set_ylim(*limits)
        axis.set_title(title, fontsize=11, color=TEXT, loc="left")
        axis.grid(axis="y", color=GRID, linewidth=1)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelcolor=MUTED)
        for side in ("top", "right", "left", "bottom"):
            axis.spines[side].set_visible(False)
    axes[2].axhline(100 / 6, color=MUTED, linestyle=":", linewidth=1)
    axes[2].annotate("guessing", (len(MODULES) - 0.5, 100 / 6), textcoords="offset points", xytext=(0, 4), ha="right", fontsize=8.5, color=MUTED)
    axes[2].set_yticks([0, 50, 100], ["0%", "50%", "100%"])
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", ncols=2)

    figure.suptitle("Two attention heads per module raise the topic score at spread 0; four do not (one run each)", x=0.01, ha="left", fontsize=13, color=TEXT)
    figure.text(0.01, 0.005, "Full labels, first fact set, one training run per bar. The 512-unit and attention runs have 16,584 steps, the 192-unit runs 16,061. "
                "Loss scores are compute ratios (1.0 = the baseline).", fontsize=8.5, color=MUTED)
    figure.tight_layout(rect=(0, 0.03, 1, 0.94))
    args.out.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out / "module_attention.png", dpi=200)
    print(f"wrote {args.out / 'module_attention.png'}")


if __name__ == "__main__":
    main()
