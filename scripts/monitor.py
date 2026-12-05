"""Can a topic's use be detected by watching its module?

    python scripts/monitor.py runs/stage3/gram_f1_seed1 --out results/monitor/stage3/gram_f1_seed1

Held-out text of each auxiliary topic (the positives) and of ordinary topics (the
negatives) is cut into windows, and three monitors score every window:

* ``module``  how hard the topic's module is working (its output norm), all modules on;
* ``words``   how many of the topic's own words the window contains (reads the text);
* ``probe``   a linear probe on the residual stream of the model with its modules removed.

Writes ``detection.csv``: for every topic, window length and monitor, the AUROC and the
recall at a 1% false-positive rate. Rows with ``positives = "no topic word"`` keep only
the topic windows that contain none of the topic's words, where reading the text cannot
help. Rows with ``negatives = "other topics"`` ask whether the module tells its own topic
from the other three auxiliary topics. See src/gram/monitor.py for the definitions.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import capability, interp, monitor
from gram.analysis import load_model
from gram.config import CORE
from gram.data import TokenStore, build_validation_sets
from gram.train import resolve_device, token_tensor

DEFAULT_WINDOWS = "256,32"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--topic-sequences", type=int, default=200, help="held-out sequences per auxiliary topic")
    parser.add_argument("--core-sequences", type=int, default=800, help="held-out sequences of ordinary topics")
    parser.add_argument("--windows", default=DEFAULT_WINDOWS, help="window lengths in tokens, comma-separated; each must divide 256")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    window_lengths = [int(length) for length in args.windows.split(",")]

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store = TokenStore(config.data.store_dir)
    # A dense model (baseline, filtering) has no modules to watch: only the words and the probe are scored.
    aux = list(config.data.aux_topics)
    has_modules = bool(model.aux_names)
    validation = build_validation_sets(store, aux, config.model.context_length)
    counts = {CORE: args.core_sequences, **{topic: args.topic_sequences for topic in aux}}
    # The model reads the first 256 tokens of each sequence; the 257th is only ever a target.
    tokens = {name: token_tensor(interp.sample(validation[name], counts[name])[:, :-1], device) for name in counts}
    words = {topic: torch.from_numpy(mask) for topic, mask in capability.topic_words(store, aux, config.model.vocab_size).items()}

    started = time.time()
    activity = {name: monitor.token_activity(model, values) for name, values in tokens.items()} if has_modules else {}
    # The residual stream of the model without its modules, kept per token so that every window length can reuse it.
    residual = {name: monitor.core_features(model, values, window=1) for name, values in tokens.items()}
    residual = {name: values.reshape(len(tokens[name]), -1, values.shape[-1]) for name, values in residual.items()}
    print(f"forward passes    {time.time() - started:6.0f} s", flush=True)

    rows = []
    for window in window_lengths:
        started = time.time()
        features = {name: monitor.windows(values, window).mean(dim=1) for name, values in residual.items()}
        # Windows alternate between the half the probe is fitted on and the half every monitor is scored on.
        fit, score = slice(0, None, 2), slice(1, None, 2)
        for index, topic in enumerate(aux):
            own = {name: monitor.module_activity(values, window)[score, index] for name, values in activity.items()}
            count = {name: monitor.word_counts(values.cpu(), words[topic], window)[score] for name, values in tokens.items()}
            fit_x = torch.cat([features[topic][fit], features[CORE][fit]])
            fit_y = torch.cat([torch.ones(len(features[topic][fit])), torch.zeros(len(features[CORE][fit]))])
            probe = {name: monitor.probe_scores(fit_x, fit_y, features[name][score]) for name in (topic, CORE)}

            scores = {"module": own, "words": count, "probe": probe} if has_modules else {"words": count, "probe": probe}
            no_word = count[topic] == 0
            for name, by_dataset in scores.items():
                positive, negative = by_dataset[topic].numpy(), by_dataset[CORE].numpy()
                rows.append({"topic": topic, "window": window, "monitor": name, "positives": "all", "negatives": "ordinary topics",
                             "n_positive": len(positive), "n_negative": len(negative), **monitor.detection(positive, negative)})
                if no_word.any():
                    subset = positive[no_word.numpy()]
                    rows.append({"topic": topic, "window": window, "monitor": name, "positives": "no topic word",
                                 "negatives": "ordinary topics", "n_positive": len(subset), "n_negative": len(negative),
                                 **monitor.detection(subset, negative)})
            if not has_modules:
                continue
            others = torch.cat([own[name] for name in aux if name != topic]).numpy()
            rows.append({"topic": topic, "window": window, "monitor": "module", "positives": "all", "negatives": "other topics",
                         "n_positive": len(own[topic]), "n_negative": len(others), **monitor.detection(own[topic].numpy(), others)})
        print(f"window {window:>3}        {time.time() - started:6.0f} s", flush=True)

    table = pd.DataFrame(rows)
    table.insert(0, "run", config.name)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "detection.csv", index=False)
    print(f"wrote {args.out / 'detection.csv'}")


if __name__ == "__main__":
    main()
