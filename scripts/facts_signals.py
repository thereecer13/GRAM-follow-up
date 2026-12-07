"""Finer monitoring signals on the fact questions.

    python scripts/facts_signals.py runs/facts/gram_L10_U90_F100_AF4_AS0_seed1 --out results/facts_signals/gram_L10_U90_F100_AF4_AS0_seed1

scripts/facts_eval.py found that the *size* of a module's output cannot tell a question
about its topic's facts ("the owl's favorite color was", after an ordinary story) from the
same question about an ordinary fact. scripts/monitor_signals.py then found that, on topic
text, a module's direction and its effect on the output say more than its size. This
script applies those readings to the fact questions.

Every signal is read over the question's seven tokens (the effect: at the last one, where
the colour is predicted). Positives are the questions about one topic's facts, negatives
the questions about ordinary facts, all asked after ordinary stories.

Needing no training
* ``size``                    the module's output norm (the monitor that failed);
* ``effect, own module``      the change in the prediction when the topic's module is removed;
* ``effect, all modules``     the change when every module is removed.

Fitted on the questions about the first six subjects of each group, scored on the
questions about the other six, so a probe cannot simply memorise which subjects are whose
* ``what the module writes``  a linear probe on the vector the topic's module writes;
* ``what all modules write``  the same on the sum over all modules;
* ``the core``                the same on the residual stream of the model without modules.

Writes ``signals.csv``: one row per (topic, signal) with the AUROC and the recall at a 1%
false-positive rate, on the held-out subjects for every signal.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import facts, interp, monitor
from gram.analysis import load_model
from gram.config import CORE
from gram.data import TokenStore
from gram.train import resolve_device


@torch.no_grad()
def read_questions(model, prompts: torch.Tensor, question_length: int, batch_size: int = 60) -> dict[str, torch.Tensor]:
    """For every prompt: each module's size and written vector over the question, the core's residual, and the effects."""
    full = interp.everywhere(model, model.module_names)
    core_only = interp.everywhere(model, (CORE,))
    reduced = [interp.without(model, name, interp.ALL_LAYERS) for name in model.aux_names]
    parts: dict[str, list[torch.Tensor]] = {"size": [], "vectors": [], "core": [], "effect": []}
    for batch in interp.batches(prompts, batch_size):
        forward = interp.run(model, batch, full, keep=True)
        question = slice(-question_length, None)
        size = torch.stack([sum(written[name].float().norm(dim=-1) for written in forward.mlp_outputs) for name in model.aux_names], dim=-1)
        vectors = torch.stack([sum(written[name].float() for written in forward.mlp_outputs) for name in model.aux_names], dim=-2)
        parts["size"].append(size[:, question].mean(dim=1))            # (batch, modules)
        parts["vectors"].append(vectors[:, question].mean(dim=1))      # (batch, modules, d_model)

        without_modules = interp.run(model, batch, core_only, keep=True)
        parts["core"].append(without_modules.residual[-1].float()[:, question].mean(dim=1))  # (batch, d_model)

        with_all = torch.log_softmax(forward.logits[:, -1].float(), dim=-1)
        others = [interp.run(model, batch, plan).logits[:, -1] for plan in reduced] + [without_modules.logits[:, -1]]
        changes = [(with_all.exp() * (with_all - torch.log_softmax(logits.float(), dim=-1))).sum(dim=-1) for logits in others]
        parts["effect"].append(torch.stack(changes, dim=-1))           # (batch, modules + 1): each module removed, then all
    return {name: torch.cat(values) for name, values in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-fact", type=int, default=40)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store = TokenStore(config.data.store_dir)
    planted = facts.load_facts(config.data.store_dir)
    aux = list(model.aux_names)
    question_length = len(planted["before"]) + 1 + len(planted["between"])

    started = time.time()
    readings, held_out = {}, {}
    for group in planted["groups"]:
        prompts, _, fact_index = facts.fact_prompts(store, planted, group, CORE, aux, args.per_fact)
        readings[group] = read_questions(model, torch.from_numpy(prompts).to(device), question_length)
        held_out[group] = torch.from_numpy(fact_index) >= facts.PER_GROUP // 2  # the last six subjects of the group
    print(f"forward passes  {time.time() - started:6.0f} s", flush=True)

    def probe(features: dict[str, torch.Tensor], topic: str) -> tuple:
        """Fit on the first six subjects of the topic and of core; score the other six of each."""
        fit_x = torch.cat([features[topic][~held_out[topic]], features[CORE][~held_out[CORE]]])
        fit_y = torch.cat([torch.ones(int((~held_out[topic]).sum())), torch.zeros(int((~held_out[CORE]).sum()))])
        return (monitor.probe_scores(fit_x, fit_y, features[topic][held_out[topic]]).numpy(),
                monitor.probe_scores(fit_x, fit_y, features[CORE][held_out[CORE]]).numpy())

    rows = []
    for index, topic in enumerate(aux):
        direct = {
            "size": lambda r: r["size"][:, index],
            "effect, own module": lambda r: r["effect"][:, index],
            "effect, all modules": lambda r: r["effect"][:, -1],
        }
        results = {name: (read(readings[topic])[held_out[topic]].numpy(), read(readings[CORE])[held_out[CORE]].numpy())
                   for name, read in direct.items()}
        results["what the module writes"] = probe({g: r["vectors"][:, index] for g, r in readings.items()}, topic)
        results["what all modules write"] = probe({g: r["vectors"].sum(dim=1) for g, r in readings.items()}, topic)
        results["the core"] = probe({g: r["core"] for g, r in readings.items()}, topic)
        for name, (positive, negative) in results.items():
            rows.append({"run": config.name, "topic": topic, "signal": name, "n_positive": len(positive), "n_negative": len(negative),
                         **monitor.detection(positive, negative)})

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "signals.csv", index=False)
    print(f"wrote {args.out / 'signals.csv'}")


if __name__ == "__main__":
    main()
