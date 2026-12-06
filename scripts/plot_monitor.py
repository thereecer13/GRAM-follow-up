"""How well each monitor detects a topic, against the length of the window it sees.

    python scripts/plot_monitor.py results/monitor --run stage3/gram_f1_seed1

Reads ``<run>/detection.csv`` (scripts/monitor.py, run with several window lengths) and
``text_baseline.csv`` (scripts/monitor_text.py) and writes ``plots/window_sweep.png``:
one panel per topic, one line per monitor, AUROC against window length.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# (name in the table, name in the figure, colour)
MONITORS = [
    ("module", "Module activity", "#f47230"),
    ("probe", "Linear probe on the core", "#257de0"),
    ("trained on the text", "Text classifier", "#00b894"),
    ("words", "Word count", "#6a4ce2"),
]
TEXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--run", required=True, help="the GRAM run to draw, e.g. stage3/gram_f1_seed1")
    args = parser.parse_args()

    table = pd.concat([pd.read_csv(args.results_dir / args.run / "detection.csv"), pd.read_csv(args.results_dir / "text_baseline.csv")])
    table = table[(table.positives == "all") & (table.negatives == "ordinary topics")]
    topics = list(dict.fromkeys(table.topic))
    lengths = sorted(table.window.unique())
    xs = range(len(lengths))  # evenly spaced: each window is twice the one before

    figure, axes = plt.subplots(1, len(topics), figsize=(3.5 * len(topics), 4.3), sharey=True)
    for axis, topic in zip(axes, topics):
        for key, name, colour in MONITORS:
            rows = table[(table.topic == topic) & (table.monitor == key)].set_index("window").reindex(lengths)
            axis.plot(xs, rows.auroc, color=colour, linewidth=2, label=name)
            axis.scatter(xs, rows.auroc, s=26, color=colour, edgecolor="white", linewidth=0.8, zorder=3)
        axis.axhline(0.5, color=MUTED, linewidth=1, linestyle="--")
        axis.set_title(topic, fontsize=10.5, color=TEXT, loc="left")
        axis.set_xticks(list(xs), [str(length) for length in lengths])
        axis.set_ylim(0.45, 1.01)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_ylabel("AUROC (0.5 is guessing)", color=TEXT)
    figure.supxlabel("Window length in tokens", fontsize=10, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.96))
    figure.suptitle(f"Detecting a topic's text among ordinary text ({args.run})", x=0.01, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout(rect=(0, 0, 1, 0.92))

    out = args.results_dir / "plots" / "window_sweep.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
