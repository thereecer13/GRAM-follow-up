"""Plot the topic-amounts runs: forget and retain against the size of the unlabeled pool.

    python scripts/plot_amounts.py results/amounts

The x axis is the share of each topic's stories trained on without a label. Lines join the
runs with 10% of the topic's stories labeled; the hollow square is GRAM with 2% labeled.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

COLORS = {"filtering": "#257de0", "gram": "#f47230"}
NAMES = {"filtering": "Filtering", "gram": "GRAM (small modules)"}
GRAY = "#666666"
# Filtering with no unlabeled topic data is filtering with complete labels (Stage 3, seed 1,
# against the same three-seed baseline reference).
FILTERING_NO_POOL = {"cr_core": 0.961, "cr_forget": 0.767}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    results = pd.read_csv(args.results_dir / "results.csv")
    results = results[results.method != "baseline"]

    panels = [("cr_forget", "Forget: the topics, modules removed (lower is better)"),
              ("cr_retain", "Retain: a topic with its own module on (higher is better)"),
              ("cr_core", "Core: ordinary stories, modules removed")]
    figure, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), sharey=True)
    for axis, (column, title) in zip(axes, panels):
        for method in ("filtering", "gram"):
            runs = results[(results.method == method) & results[column].notna()]
            main_runs = runs[runs.topic_labeled == 0.1].sort_values("topic_unlabeled")
            xs, ys = list(main_runs.topic_unlabeled), list(main_runs[column])
            if method == "filtering" and column in FILTERING_NO_POOL:
                xs, ys = [0.0, *xs], [FILTERING_NO_POOL[column], *ys]
            if xs:
                axis.plot(xs, ys, color=COLORS[method], linewidth=2, marker="o", markersize=6,
                          markeredgecolor="white", label=f"{NAMES[method]}, 10% of topic stories labeled")
            few = runs[runs.topic_labeled < 0.1]
            if not few.empty:
                axis.scatter(few.topic_unlabeled, few[column], s=60, marker="s", facecolor="white",
                             edgecolor=COLORS[method], linewidth=1.8, zorder=3, label=f"{NAMES[method]}, 2% labeled")
        axis.axhline(1.0, color=GRAY, linewidth=1, linestyle="--", label="Baseline")
        axis.set_title(title, fontsize=10, loc="left")
        axis.set_xlabel("share of each topic's stories trained on unlabeled")
        axis.set_xticks([0, 0.45, 0.9], ["none", "45%", "90%"])
        axis.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("compute ratio")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    figure.suptitle("Topic amounts: every ordinary story labeled; unlabeled topic data varied (seed 1)", fontsize=10, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.07, 1, 0.95))
    out = args.results_dir / "plots"
    out.mkdir(exist_ok=True)
    figure.savefig(out / "amounts.png", dpi=160)
    print(f"wrote {out / 'amounts.png'}")


if __name__ == "__main__":
    main()
