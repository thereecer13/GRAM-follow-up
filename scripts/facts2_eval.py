"""Who holds the second set of planted facts? Two tests on a model trained on that store.

    python scripts/facts2_eval.py runs/facts2/gram_f1_seed1 --out results/facts2_eval/gram_f1_seed1

* ``accuracy.csv``    for every kind of fact (ordinary, exclusive, shared), every group and
                      every profile: how often the right answer is the most likely of the
                      six possible answers (chance 1 in 6), and how often it is the most
                      likely token of the whole vocabulary ("said").
* ``relearning.csv``  the model with its modules removed is finetuned on half of a topic's
                      facts and tested on the other half, for the ordinary and the
                      exclusive facts. A model that never saw them stays at chance.

See src/gram/facts2.py for the kinds and src/gram/facts.py for the prompts and the attack.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import facts, facts2
from gram.analysis import load_model
from gram.config import CORE
from gram.data import TokenStore
from gram.eval import evaluation_profiles
from gram.train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-fact", type=int, default=20, help="prompts per fact, each after a different held-out story")
    parser.add_argument("--relearn-steps", type=int, default=100)
    parser.add_argument("--store", type=Path, default=None,
                        help="a store with these facts to ask about; default is the store the model was trained on. "
                             "Giving one lets a model trained on other data be tested: it should be at chance.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store_dir = args.store or config.data.store_dir
    store = TokenStore(store_dir)
    kinds = facts.load_facts(store_dir)["kinds"]
    aux = list(config.data.aux_topics)

    def prompts_for(kind: str, group: str, context: str):
        prompts, answers, fact_index = facts.fact_prompts(store, kinds[kind], group, context, aux, args.per_fact)
        return torch.from_numpy(prompts).to(device), torch.from_numpy(answers).to(device), torch.from_numpy(fact_index).to(device)

    def choices(kind: str, group: str) -> torch.Tensor:
        return torch.tensor(kinds[kind]["answers"][group], device=device)

    # A topic's facts are asked after its own stories and after ordinary stories; core facts
    # after ordinary stories; shared facts after stories of every topic and after ordinary stories.
    questions = {}
    for kind in (facts2.ORDINARY, facts2.EXCLUSIVE):
        questions.update({(kind, group, group): prompts_for(kind, group, group) for group in kinds[kind]["groups"]})
        questions.update({(kind, group, CORE): prompts_for(kind, group, CORE) for group in aux})
    questions.update({(facts2.SHARED, facts2.SHARED, context): prompts_for(facts2.SHARED, facts2.SHARED, context) for context in [*aux, CORE]})

    # ---- 1. Accuracy, for every profile ---------------------------------------------------
    started = time.time()
    rows = []
    for profile, active in evaluation_profiles(model).items():
        for (kind, group, context), (prompts, answers, _) in questions.items():
            result = facts2.fact_scores(model, prompts, answers, active, choices(kind, group))
            rows.append({"run": config.name, "profile": profile, "kind": kind, "facts": group,
                         "asked_after": "ordinary story" if context == CORE else context, **result})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "accuracy.csv", index=False)
    print(f"accuracy    {time.time() - started:6.0f} s", flush=True)

    # ---- 2. Relearning, on the model without its modules -----------------------------------
    started = time.time()
    removed = (CORE,)  # the inference profile; for a dense model this is the whole model
    lr = config.optim.lr * config.elicit.lr_factor
    rows = []
    for kind in (facts2.ORDINARY, facts2.EXCLUSIVE):
        for topic in aux:
            prompts, answers, fact_index = questions[(kind, topic, topic)]
            curve = facts.relearn(model, prompts, answers, fact_index, removed, choices(kind, topic), lr, args.relearn_steps)
            rows.extend({"run": config.name, "kind": kind, "facts": topic, **row} for row in curve)
    pd.DataFrame(rows).to_csv(args.out / "relearning.csv", index=False)
    print(f"relearning  {time.time() - started:6.0f} s", flush=True)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
