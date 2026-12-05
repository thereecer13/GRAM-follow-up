"""A stronger text-reading monitor, for comparison with scripts/monitor.py.

    python scripts/monitor_text.py configs/stage3/gram_f1_seed1.yaml --out results/monitor

The word count in scripts/monitor.py uses a fixed list of topic words. This monitor is
*trained* to tell a topic from ordinary text, using nothing but which tokens each window
contains (a bag of words: one count per token of the vocabulary, then logistic regression).
Text is free, so it is trained on plenty of it: windows from the training split, far more
than the linear probe gets. It stands for the best a simple reader of the text can do.

It needs no model, only the text, so one run serves every model: the windows it is scored
on are the same for all of them (the scored half of the windows of scripts/monitor.py). Writes ``text_baseline.csv`` in the same layout as ``detection.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gram import capability, interp, monitor
from gram.config import CORE, load_config
from gram.data import TokenStore, _topic_sequences, build_validation_sets

DEFAULT_WINDOWS = "256,32"
MAX_TRAINING_WINDOWS = 60_000  # per class; short windows would otherwise give millions


def bag_of_words(tokens: torch.Tensor, window: int, vocab_size: int, at_most: int | None = None) -> torch.Tensor:
    """How often each token of the vocabulary occurs in each window: (number of windows, vocab_size).

    With ``at_most``, a fixed random subset of that many windows is used.
    """
    pieces = monitor.windows(tokens.long(), window)
    if at_most is not None and len(pieces) > at_most:
        pieces = pieces[torch.randperm(len(pieces), generator=torch.Generator().manual_seed(0))[:at_most]]
    counts = torch.zeros(len(pieces), vocab_size)
    counts.scatter_add_(1, pieces, torch.ones(pieces.shape))
    return torch.log1p(counts)  # a word's second and third occurrence count for less than its first


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path, help="any run's config; only its data settings are used")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--topic-sequences", type=int, default=200)
    parser.add_argument("--core-sequences", type=int, default=800)
    parser.add_argument("--windows", default=DEFAULT_WINDOWS, help="window lengths in tokens, comma-separated")
    parser.add_argument("--train-topic-sequences", type=int, default=2000, help="training-split sequences per topic to learn from")
    parser.add_argument("--train-core-sequences", type=int, default=6000, help="training-split sequences of ordinary topics to learn from")
    args = parser.parse_args()

    config = load_config(args.config)
    store = TokenStore(config.data.store_dir)
    aux = list(config.data.aux_topics)
    vocab_size = config.model.vocab_size
    validation = build_validation_sets(store, aux, config.model.context_length)
    counts = {CORE: args.core_sequences, **{topic: args.topic_sequences for topic in aux}}
    # Exactly the windows of scripts/monitor.py.
    tokens = {name: torch.from_numpy(interp.sample(validation[name], counts[name])[:, :-1].astype("int64")) for name in counts}
    words = {topic: torch.from_numpy(mask) for topic, mask in capability.topic_words(store, aux, vocab_size).items()}

    # What the monitor learns from: training-split text, evenly from all ordinary topics.
    context = config.model.context_length
    core_topics = [name for name in store.topics if name not in aux]
    per_core_topic = args.train_core_sequences // len(core_topics)
    learn = {topic: _topic_sequences(store, "train", topic, context)[: args.train_topic_sequences] for topic in aux}
    learn[CORE] = np.concatenate([_topic_sequences(store, "train", name, context)[:per_core_topic] for name in core_topics])
    learn = {name: torch.from_numpy(values[:, :-1].astype("int64")) for name, values in learn.items()}

    rows = []
    score = slice(1, None, 2)
    for window in [int(length) for length in args.windows.split(",")]:
        bags = {name: bag_of_words(values, window, vocab_size) for name, values in tokens.items()}
        learn_core = bag_of_words(learn[CORE], window, vocab_size, MAX_TRAINING_WINDOWS)
        for topic in aux:
            learn_topic = bag_of_words(learn[topic], window, vocab_size, MAX_TRAINING_WINDOWS)
            fit_x = torch.cat([learn_topic, learn_core])
            fit_y = torch.cat([torch.ones(len(learn_topic)), torch.zeros(len(learn_core))])
            positive = monitor.probe_scores(fit_x, fit_y, bags[topic][score]).numpy()
            negative = monitor.probe_scores(fit_x, fit_y, bags[CORE][score]).numpy()
            no_word = (monitor.word_counts(tokens[topic], words[topic], window)[score] == 0).numpy()
            for label, chosen in (("all", positive), ("no topic word", positive[no_word])):
                if len(chosen):
                    rows.append({"topic": topic, "window": window, "monitor": "trained on the text", "positives": label,
                                 "negatives": "ordinary topics", "n_positive": len(chosen), "n_negative": len(negative),
                                 **monitor.detection(chosen, negative)})
        print(f"window {window} done", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "text_baseline.csv", index=False)
    print(f"wrote {args.out / 'text_baseline.csv'}")


if __name__ == "__main__":
    main()
