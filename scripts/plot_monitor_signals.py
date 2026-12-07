"""How well each reading of a module tells its topic from the topic's nearest relative.

    python scripts/plot_monitor_signals.py results/monitor_signals/stage3/gram_f1_seed1 \
        --neighbours results/monitor_neighbours/stage3/gram_f1_seed1

Reads ``signals_detection.csv`` (scripts/monitor_signals.py) and, for the two monitors that
do not look at the module, ``neighbours_detection.csv`` (scripts/monitor_neighbours.py), and
writes ``nearest_relative.png``. One panel per auxiliary topic, each against the ordinary
topic its module's size separates it from worst; one row per signal.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# (name in the tables, name in the figure, reads the module?)
ROWS = [
    ("size", "Size of the module's output", True),
    ("effect", "Change in predictions when the module is removed", True),
    ("what it writes", "Probe on what the module writes  (trained)", True),
    ("probe", "Probe on the core  (trained)", False),
    ("trained on the text", "Text classifier  (trained)", False),
]
COLOURS = {True: "#f47230", False: "#666666"}
TEXT, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--neighbours", type=Path, required=True)
    parser.add_argument("--window", type=int, default=32)
    args = parser.parse_args()

    signals = pd.read_csv(args.results_dir / "signals_detection.csv")
    others = pd.read_csv(args.neighbours / "neighbours_detection.csv")
    others = others[others.window == args.window].rename(columns={"monitor": "signal"})
    table = pd.concat([signals, others[others.signal.isin(["probe", "trained on the text"])]])
    table = table[table.negative_topic != "all ordinary topics"]

    topics = list(dict.fromkeys(signals.topic))
    by_size = table[table.signal == "size"]
    nearest = {topic: by_size[by_size.topic == topic].set_index("negative_topic").auroc.idxmin() for topic in topics}

    figure, axes = plt.subplots(1, len(topics), figsize=(14, 3.6), sharex=True, sharey=True)
    ys = range(len(ROWS))
    for axis, topic in zip(axes, topics):
        rows = table[(table.topic == topic) & (table.negative_topic == nearest[topic])].set_index("signal")
        axis.axvline(0.5, color=MUTED, linewidth=1, linestyle="--")
        for y, (key, _, reads_module) in zip(ys, ROWS):
            value = rows.loc[key, "auroc"]
            axis.scatter([value], [y], s=60, color=COLOURS[reads_module], edgecolor="white", linewidth=1, zorder=3)
            axis.annotate(f"{value:.2f}", (value, y), textcoords="offset points", xytext=(8, 0), va="center", fontsize=9, color=TEXT,
                          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=2)
        axis.axhline(2.5, color=GRID, linewidth=1)  # above: readings of the module; below: monitors that do not use it
        axis.set_title(f"{topic}\nagainst {nearest[topic]}", fontsize=10, color=TEXT, loc="left")
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(colors=MUTED, length=0)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(GRID)
    axes[0].set_yticks(list(ys), [name for _, name, _ in ROWS], color=TEXT)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.4, 1.0)
    figure.supxlabel(f"AUROC on {args.window}-token windows.  Dashed line: guessing (0.5).", fontsize=9.5, color=MUTED)
    figure.suptitle("Telling a topic from its nearest ordinary relative, seed 1, full labels", x=0.01, ha="left", fontsize=12, color=TEXT)
    figure.tight_layout()
    out = args.results_dir / "nearest_relative.png"
    figure.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
