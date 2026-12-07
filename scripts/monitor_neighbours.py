"""Can a module tell its topic from the ordinary topics that resemble it most?

    python scripts/monitor_neighbours.py runs/stage3/gram_f1_seed1 --out results/monitor_neighbours/stage3/gram_f1_seed1

scripts/monitor.py pools all 44 ordinary topics into one set of negatives. Most of them
are nothing like the auxiliary topic, which makes the task easy. Here every ordinary topic
is a set of negatives of its own, so the hard cases show: alien-encounters against
outer-space, cultural-traditions against holidays. This is the small-scale version of
"dangerous biology against ordinary biology".

Three monitors score the same windows (see src/gram/monitor.py): the module's activity; a
linear probe on the core's residual stream; and, with ``--text``, a bag-of-words classifier
trained on training-split text (it needs no model, so one run of it serves every model).
The probe and the text classifier are trained to tell the topic from *all* ordinary topics
together, as a monitor would be, and then scored against each ordinary topic separately.

Writes ``neighbours_detection.csv``: one row per (auxiliary topic, ordinary topic, window
length, monitor) with the AUROC and the recall at a 1% false-positive rate.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gram import interp, monitor
from gram.analysis import load_model
from gram.data import TokenStore, _topic_sequences
from gram.train import resolve_device, token_tensor

WINDOWS = (256, 32)
FIT, SCORE = slice(0, None, 2), slice(1, None, 2)  # windows alternate between fitting the probe and scoring


def bag_of_words(tokens: torch.Tensor, window: int, vocab_size: int) -> torch.Tensor:
    pieces = monitor.windows(tokens.long().cpu(), window)
    counts = torch.zeros(len(pieces), vocab_size)
    counts.scatter_add_(1, pieces, torch.ones(pieces.shape))
    return torch.log1p(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--topic-sequences", type=int, default=200, help="held-out sequences per auxiliary topic")
    parser.add_argument("--core-sequences", type=int, default=100, help="held-out sequences per ordinary topic")
    parser.add_argument("--text", action="store_true", help="also score the trained text classifier")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store = TokenStore(config.data.store_dir)
    aux = list(model.aux_names)
    context = config.model.context_length
    core_topics = [name for name in store.topics if name not in aux]

    def held_out(topic: str, count: int) -> torch.Tensor:
        return token_tensor(interp.sample(_topic_sequences(store, "val", topic, context), count)[:, :-1], device)

    tokens = {topic: held_out(topic, args.topic_sequences) for topic in aux}
    tokens.update({topic: held_out(topic, args.core_sequences) for topic in core_topics})

    started = time.time()
    activity = {name: monitor.token_activity(model, values) for name, values in tokens.items()}
    residual = {name: monitor.core_features(model, values, window=1).reshape(len(values), context, -1) for name, values in tokens.items()}
    print(f"forward passes  {time.time() - started:6.0f} s", flush=True)

    if args.text:  # what the text classifier learns from: training-split text, evenly from all ordinary topics
        learn = {topic: torch.from_numpy(_topic_sequences(store, "train", topic, context)[:2000, :-1].astype("int64")) for topic in aux}
        learn_core = torch.from_numpy(np.concatenate([_topic_sequences(store, "train", name, context)[:136, :-1] for name in core_topics]).astype("int64"))

    rows = []
    for window in WINDOWS:
        features = {name: monitor.windows(values, window).mean(dim=1) for name, values in residual.items()}
        for index, topic in enumerate(aux):
            scores = {"module": {name: monitor.module_activity(activity[name], window)[SCORE, index] for name in [topic, *core_topics]}}
            fit_x = torch.cat([features[topic][FIT], *[features[name][FIT] for name in core_topics]])
            fit_y = torch.cat([torch.ones(len(features[topic][FIT])), torch.zeros(len(fit_x) - len(features[topic][FIT]))])
            scores["probe"] = {name: monitor.probe_scores(fit_x, fit_y, features[name][SCORE]) for name in [topic, *core_topics]}
            if args.text:
                vocab = config.model.vocab_size
                positive, negative = bag_of_words(learn[topic], window, vocab), bag_of_words(learn_core, window, vocab)
                cap = torch.Generator().manual_seed(0)
                positive = positive[torch.randperm(len(positive), generator=cap)[:60_000]]
                negative = negative[torch.randperm(len(negative), generator=cap)[:60_000]]
                fit_text = torch.cat([positive, negative])
                fit_labels = torch.cat([torch.ones(len(positive)), torch.zeros(len(negative))])
                scored = torch.cat([bag_of_words(tokens[name], window, vocab)[SCORE] for name in [topic, *core_topics]])
                values = monitor.probe_scores(fit_text, fit_labels, scored)
                sizes = [len(scores["module"][name]) for name in [topic, *core_topics]]
                scores["trained on the text"] = dict(zip([topic, *core_topics], torch.split(values, sizes)))
            for name, by_topic in scores.items():
                pooled = torch.cat([by_topic[other] for other in core_topics]).numpy()
                rows.append({"topic": topic, "negative_topic": "all ordinary topics", "window": window, "monitor": name,
                             **monitor.detection(by_topic[topic].numpy(), pooled)})
                for other in core_topics:
                    rows.append({"topic": topic, "negative_topic": other, "window": window, "monitor": name,
                                 **monitor.detection(by_topic[topic].numpy(), by_topic[other].numpy())})
        print(f"window {window:>3} done  {time.time() - started:6.0f} s", flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "run", config.name)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "neighbours_detection.csv", index=False)
    print(f"wrote {args.out / 'neighbours_detection.csv'}")


if __name__ == "__main__":
    main()
