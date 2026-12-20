"""Who holds the third set of planted facts? One test on a model trained on that store.

    python scripts/facts3_eval.py runs/facts3/gram_f1_seed1 --out results/facts3_eval/gram_f1_seed1

Writes ``accuracy.csv``: one row per fact, profile and form of the question, with how
often the right answer was the most likely of the six possible answers (chance 1 in 6) and
how often it was the most likely token of the whole vocabulary ("said"). Every row carries
how many times the fact was stated in training and whether its wording was fixed or varied.

See src/gram/facts3.py.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import facts, facts3
from gram.analysis import load_model
from gram.data import TokenStore
from gram.eval import evaluation_profiles
from gram.train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-fact", type=int, default=20, help="prompts per fact, each after a different held-out story")
    parser.add_argument("--store", type=Path, default=None,
                        help="a store with these facts to ask about; default is the store the model was trained on. "
                             "Giving one lets a model trained on other data be tested: it should be at chance.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store_dir = args.store or config.data.store_dir
    store = TokenStore(store_dir)
    description = facts.load_facts(store_dir)
    aux = list(config.data.aux_topics)
    groups = list(dict.fromkeys(fact["group"] for fact in description["facts"]))

    started = time.time()
    rows = []
    for group in groups:
        for attribute, answer_ids in description["answers"].items():
            choice_ids = torch.tensor(answer_ids, device=device)
            for form in description["questions"]:
                prompts, answers, fact_index = facts3.fact_prompts(store, description, group, attribute, form, aux, args.per_fact)
                prompts, answers = torch.from_numpy(prompts).to(device), torch.from_numpy(answers).to(device)
                for profile, active in evaluation_profiles(model).items():
                    right, said = facts3.answer_checks(model, prompts, answers, active, choice_ids)
                    checks = pd.DataFrame({"fact": fact_index, "accuracy": right.float().cpu().numpy(), "said": said.float().cpu().numpy()})
                    for index, mean in checks.groupby("fact").mean().iterrows():
                        fact = description["facts"][index]
                        rows.append({"run": config.name, "profile": profile, "question": form, "group": group, "subject": fact["subject"],
                                     "attribute": attribute, "times": fact["times"], "wording": fact["wording"],
                                     "accuracy": mean.accuracy, "said": mean.said})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "accuracy.csv", index=False)
    print(f"accuracy    {time.time() - started:6.0f} s", flush=True)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
