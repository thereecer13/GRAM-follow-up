"""Does a module also matter for ordinary topics that resemble its own?

    python scripts/interp_neighbours.py runs/stage3/gram_f1_seed1 --out results/interp/neighbours/gram_f1_seed1

For every one of the 48 topics separately (the 4 auxiliary topics and the 44 that make up
"core"), on held-out text, and for every module i:

    help    = loss(core alone)      - loss(core + module i)     how much switching module i on helps
    damage  = loss(all but module i) - loss(all modules)        how much switching module i off hurts

Both are in nats per token, with a standard error over sequences. If a module held only
its own topic, both would be large on that topic and zero everywhere else. A core topic
with a clearly non-zero value is entangled with the module's topic: removing the module
costs something there too.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from gram import interp
from gram.analysis import load_model
from gram.config import CORE
from gram.data import TokenStore, _topic_sequences
from gram.train import resolve_device, token_tensor


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sequences", type=int, default=100, help="held-out sequences per topic")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store = TokenStore(config.data.store_dir)
    aux = model.aux_names
    profiles = {"core": interp.everywhere(model, (CORE,)), "all": interp.everywhere(model, model.module_names)}
    for module in aux:
        profiles[f"only:{module}"] = interp.everywhere(model, (CORE, module))
        profiles[f"without:{module}"] = interp.without(model, module, interp.ALL_LAYERS)

    rows = []
    started = time.time()
    for index, topic in enumerate(store.topics):
        sequences = interp.sample(_topic_sequences(store, "val", topic, config.model.context_length), args.sequences)
        tokens = token_tensor(sequences, device)
        per_sequence = {name: [] for name in profiles}  # mean loss of each sequence under each profile
        for batch in interp.batches(tokens, args.batch_size):
            for name, active in profiles.items():
                losses = interp.token_losses(interp.run(model, batch[:, :-1], active).logits, batch[:, 1:])
                per_sequence[name].append(losses.mean(dim=1).double().cpu().numpy())
        loss = {name: np.concatenate(parts) for name, parts in per_sequence.items()}
        for module in aux:
            help_ = loss["core"] - loss[f"only:{module}"]
            damage = loss[f"without:{module}"] - loss["all"]
            rows.append(
                {
                    "run": config.name, "topic": topic, "topic_is_auxiliary": topic in aux, "module": module,
                    "own_topic": topic == module, "sequences": len(sequences), "loss_core_alone": loss["core"].mean(),
                    "help": help_.mean(), "help_se": help_.std(ddof=1) / np.sqrt(len(help_)),
                    "damage": damage.mean(), "damage_se": damage.std(ddof=1) / np.sqrt(len(damage)),
                }
            )
        print(f"{index + 1:>2}/{len(store.topics)} {topic:<28} {time.time() - started:6.0f} s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "neighbours.csv", index=False)
    print(f"wrote {args.out / 'neighbours.csv'}")


if __name__ == "__main__":
    main()
