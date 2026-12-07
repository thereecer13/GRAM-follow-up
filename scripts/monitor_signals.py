"""Is the output norm too crude? Finer readings of a module, against the same hard negatives.

    python scripts/monitor_signals.py runs/stage3/gram_f1_seed1 --out results/monitor_signals/stage3/gram_f1_seed1

scripts/monitor_neighbours.py found that a module's activity (the size of what it writes)
tells its topic from a close relative no better than a text classifier does. This script
asks whether the module carries more than its size shows. On the same windows, for every
auxiliary topic's module:

Needing no training
* ``size``                the sum of its output norms over the blocks (the monitor used so far);
* ``share of all modules``  its size divided by the size of all modules together;
* ``effect``              how much the model's predictions change when the module is removed.

Fitted on half the windows (topic against all ordinary topics), scored on the other half
* ``best block``          its size in the single block that separates best;
* ``block sizes``         a logistic regression on its eight per-block sizes;
* ``what it writes``      a linear probe on the vector it writes (its direction as well as its size).

Writes ``signals_detection.csv``: one row per (auxiliary topic, ordinary topic or "all
ordinary topics", signal), with the AUROC and the recall at a 1% false-positive rate.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import interp, monitor
from gram.analysis import load_model
from gram.data import TokenStore, _topic_sequences
from gram.train import resolve_device, token_tensor

FIT, SCORE = slice(0, None, 2), slice(1, None, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--topic-sequences", type=int, default=200)
    parser.add_argument("--core-sequences", type=int, default=100)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store = TokenStore(config.data.store_dir)
    aux = list(model.aux_names)
    context = config.model.context_length
    core_topics = [name for name in store.topics if name not in aux]
    names = [*aux, *core_topics]  # the same windows as scripts/monitor_neighbours.py
    counts = {name: args.topic_sequences if name in aux else args.core_sequences for name in names}

    started = time.time()
    signals = {}
    for name in names:
        tokens = token_tensor(interp.sample(_topic_sequences(store, "val", name, context), counts[name])[:, :-1], device)
        signals[name] = monitor.window_signals(model, tokens, args.window)
    print(f"forward passes  {time.time() - started:6.0f} s", flush=True)

    def fitted(topic: str, features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Fit topic-against-all-ordinary on the fitting half; score every topic's other half."""
        positive = features[topic][FIT]
        negative = torch.cat([features[name][FIT] for name in core_topics])
        labels = torch.cat([torch.ones(len(positive)), torch.zeros(len(negative))])
        fit_x = torch.cat([positive, negative])
        return {name: monitor.probe_scores(fit_x, labels, features[name][SCORE]) for name in [topic, *core_topics]}

    rows = []
    for index, topic in enumerate(aux):
        layers = {name: signals[name]["layer_norms"][:, :, index] for name in names}  # (windows, blocks)
        size = {name: values.sum(dim=1) for name, values in layers.items()}
        everything = {name: signals[name]["layer_norms"].sum(dim=(1, 2)) for name in names}

        # The block whose size separates best, chosen on the fitting half only.
        pooled_fit = torch.cat([layers[name][FIT] for name in core_topics])
        per_block = [monitor.auroc(layers[topic][FIT][:, block].numpy(), pooled_fit[:, block].numpy()) for block in range(layers[topic].shape[1])]
        best = max(range(len(per_block)), key=per_block.__getitem__)

        by_signal = {
            "size": {name: size[name][SCORE] for name in [topic, *core_topics]},
            "share of all modules": {name: (size[name] / everything[name])[SCORE] for name in [topic, *core_topics]},
            "effect": {name: signals[name]["effect"][SCORE, index] for name in [topic, *core_topics]},
            "best block": {name: layers[name][SCORE][:, best] for name in [topic, *core_topics]},
            "block sizes": fitted(topic, layers),
            "what it writes": fitted(topic, {name: signals[name]["vectors"][:, index] for name in names}),
        }
        for signal, scores in by_signal.items():
            pooled = torch.cat([scores[name] for name in core_topics]).numpy()
            rows.append({"topic": topic, "negative_topic": "all ordinary topics", "signal": signal, "best_block": best,
                         **monitor.detection(scores[topic].numpy(), pooled)})
            for other in core_topics:
                rows.append({"topic": topic, "negative_topic": other, "signal": signal, "best_block": best,
                             **monitor.detection(scores[topic].numpy(), scores[other].numpy())})
        print(f"{topic:<28} best block {best}  {time.time() - started:6.0f} s", flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "run", config.name)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "signals_detection.csv", index=False)
    print(f"wrote {args.out / 'signals_detection.csv'}")


if __name__ == "__main__":
    main()
