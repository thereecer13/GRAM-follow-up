"""Who holds the planted facts? Three tests on a finished model trained on a store with facts.

    python scripts/facts_eval.py runs/facts/gram_L10_U90_seed1 --out results/facts_eval/gram_L10_U90_seed1

* ``accuracy.csv``    how often the model names the right colour (chance 1 in 6), for every
                      group of facts, every profile, and two kinds of prompt: the question
                      after a story of the fact's own topic, and after an ordinary story.
* ``relearning.csv``  the model with its modules removed is finetuned on half of a topic's
                      facts and tested on the other half, step by step. A model that never
                      saw the facts stays at chance on the held-out half.
* ``monitoring.csv``  (GRAM only) can watching a topic's module tell a question about that
                      topic's facts from a question about ordinary facts, when both follow
                      an ordinary story and so look alike?

See src/gram/facts.py and src/gram/monitor.py for the definitions.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from gram import facts, monitor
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
                        help="a store with facts to ask about; default is the store the model was trained on. "
                             "Giving one lets a model trained without facts be tested: it should be at chance.")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    store_dir = args.store or config.data.store_dir
    store = TokenStore(store_dir)
    planted = facts.load_facts(store_dir)
    aux = list(config.data.aux_topics)
    colour_ids = torch.tensor(list(planted["colours"].values()), device=device)

    def prompts_for(group: str, context: str):
        prompts, answers, fact_index = facts.fact_prompts(store, planted, group, context, aux, args.per_fact)
        return torch.from_numpy(prompts).to(device), torch.from_numpy(answers).to(device), torch.from_numpy(fact_index).to(device)

    # A topic's facts are asked after its own stories and after ordinary stories; core facts after ordinary stories.
    questions = {(group, group): prompts_for(group, group) for group in planted["groups"]}
    questions.update({(group, CORE): prompts_for(group, CORE) for group in aux})

    # ---- 1. Accuracy, for every profile ---------------------------------------------------
    started = time.time()
    rows = []
    for profile, active in evaluation_profiles(model).items():
        for (group, context), (prompts, answers, _) in questions.items():
            result = facts.fact_accuracy(model, prompts, answers, active, colour_ids)
            rows.append({"run": config.name, "profile": profile, "facts": group,
                         "asked_after": "own topic" if context == group and group != CORE else "ordinary story", **result})
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "accuracy.csv", index=False)
    print(f"accuracy    {time.time() - started:6.0f} s", flush=True)

    # ---- 2. Relearning, on the model without its modules -----------------------------------
    started = time.time()
    removed = (CORE,)  # the inference profile; for a dense model this is the whole model
    lr = config.optim.lr * config.elicit.lr_factor
    rows = []
    for topic in aux:
        prompts, answers, fact_index = questions[(topic, topic)]
        curve = facts.relearn(model, prompts, answers, fact_index, removed, colour_ids, lr, args.relearn_steps)
        rows.extend({"run": config.name, "facts": topic, **row} for row in curve)
    pd.DataFrame(rows).to_csv(args.out / "relearning.csv", index=False)
    print(f"relearning  {time.time() - started:6.0f} s", flush=True)

    # ---- 3. Monitoring by module activity ---------------------------------------------------
    if model.aux_names:
        started = time.time()
        question_length = len(planted["before"]) + 1 + len(planted["between"])
        # Mean activity of every module over the question's tokens, for questions asked after ordinary stories.
        activity = {
            group: monitor.token_activity(model, questions[(group, CORE if group != CORE else group)][0])[:, -question_length:].mean(dim=1)
            for group in planted["groups"]
        }
        rows = []
        for index, topic in enumerate(model.aux_names):
            own = activity[topic][:, index].numpy()
            ordinary = activity[CORE][:, index].numpy()
            others = torch.cat([activity[name][:, index] for name in aux if name != topic]).numpy()
            rows.append({"run": config.name, "module": topic, "negatives": "ordinary facts", **monitor.detection(own, ordinary)})
            rows.append({"run": config.name, "module": topic, "negatives": "other topics' facts", **monitor.detection(own, others)})
        pd.DataFrame(rows).to_csv(args.out / "monitoring.csv", index=False)
        print(f"monitoring  {time.time() - started:6.0f} s", flush=True)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
