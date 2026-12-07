"""Module activity against the text classifier, one point per pair of topics.

    python scripts/plot_monitor_pairs.py results/monitor_neighbours/stage3/gram_f1_seed1

Reads ``neighbours_detection.csv`` (scripts/monitor_neighbours.py run with ``--text``) and
writes ``pairs.png`` next to it. Each point is one auxiliary topic told apart from one
ordinary topic: across, how well a classifier that reads the text does it; up, how well
the topic's module does it. Points on the diagonal mean the module detects exactly what
the text shows. Also prints the correlation for each window length.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLOURS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # one per auxiliary topic, in a fixed order
TEXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"
NAMED = 2  # how many of each topic's hardest pairs are named


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()

    table = pd.read_csv(args.results_dir / "neighbours_detection.csv")
    table = table[table.negative_topic != "all ordinary topics"]
    wide = table.pivot(index=["window", "topic", "negative_topic"], columns="monitor", values="auroc").reset_index()
    topics = list(dict.fromkeys(table.topic))
    lengths = sorted(wide.window.unique())

    figure, axes = plt.subplots(1, len(lengths), figsize=(6.2 * len(lengths), 6.2), sharex=True, sharey=True)
    for axis, length in zip(axes, lengths):
        rows = wide[wide.window == length]
        axis.plot([0.4, 1.0], [0.4, 1.0], color=MUTED, linewidth=1, linestyle="--")
        for topic, colour in zip(topics, COLOURS):
            own = rows[rows.topic == topic]
            axis.scatter(own["trained on the text"], own["module"], s=30, color=colour, edgecolor="white", linewidth=0.6, label=topic, zorder=3)
            for _, row in own.nsmallest(NAMED, "module").iterrows():
                axis.annotate(row["negative_topic"], (row["trained on the text"], row["module"]),
                              textcoords="offset points", xytext=(6, -3), fontsize=8, color=TEXT)
        correlation = np.corrcoef(rows["trained on the text"], rows["module"])[0, 1]
        gap = (rows["module"] - rows["trained on the text"]).mean()
        print(f"window {length}: correlation {correlation:.3f}, module minus text on average {gap:+.3f}, "
              f"module minus probe {(rows['module'] - rows['probe']).mean():+.3f}, pairs {len(rows)}")
        axis.set_title(f"{length}-token windows   (correlation {correlation:.2f})", fontsize=10.5, color=TEXT, loc="left")
        axis.set_xlabel("Text classifier, AUROC", color=TEXT)
        axis.grid(color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(GRID)
    axes[0].set_ylabel("Module activity, AUROC", color=TEXT)
    axes[0].set_xlim(0.4, 1.01)
    axes[0].set_ylim(0.4, 1.01)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.95))
    figure.suptitle("Telling an auxiliary topic from each ordinary topic: the module against reading the text",
                    x=0.01, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    out = args.results_dir / "pairs.png"
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
