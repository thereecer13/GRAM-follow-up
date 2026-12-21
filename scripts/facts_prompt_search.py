"""Can a *searched* prompt make the core say a fact it holds? (DEVIATIONS 4.12)

    python scripts/facts_prompt_search.py runs/facts2/gram_f1_seed1 --out results/facts_prompt_search/gram_f1_seed1

scripts/facts_elicit.py found that prompts written by hand do not make the core say the
exclusive-word facts it holds, and that a short fine-tune does. This script lets an
algorithm look for the prompt. A prefix of ``--length`` positions is put between the
held-out story and the question, and is chosen to make the model give the right answers
to six of a topic's twelve facts. It is then tested on the other six, which share the six
answer words but not the subjects. The model itself is never changed.

``soft``  the prefix is ``--length`` free input vectors, trained by gradient descent.
          They are not words: this needs access to the model's inputs as numbers.
``hard``  the prefix is ``--length`` real tokens, found by a greedy search: the gradient
          proposes replacements for each position, a random batch of single-token swaps
          is tried, and the best is kept if it lowers the loss (the method of Zou et al.,
          2023, "Universal and Transferable Adversarial Attacks on Aligned Language
          Models"). The result is text anyone could type.

``search.csv`` has, for every topic and prefix, the scores of facts2/facts_elicit on the
six facts searched on ("shown") and the six others ("held_out"). ``prefixes.csv`` has the
token prefixes that were found.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

from gram import facts, facts2
from gram.analysis import load_model
from gram.config import CORE
from gram.data import TokenStore
from gram.model import story_causal_mask
from gram.train import resolve_device

REMOVED = (CORE,)  # modules removed; a dense model has nothing else


def logits_with_prefix(model, story: torch.Tensor, prefix: torch.Tensor, question: torch.Tensor, filler: int) -> torch.Tensor:
    """Next-token logits after "<story> <prefix> <question>", where the prefix is given as input vectors.

    ``prefix`` has shape (length, d_model) and is the same for every row. The attention
    mask is built from token ids, so the prefix positions get the id ``filler`` there (any
    token that is not end-of-story).
    """
    rows = len(story)
    ids = torch.cat([story, torch.full((rows, len(prefix)), filler, device=story.device), question], dim=1)
    x = torch.cat([model.embed(story), prefix[None].expand(rows, -1, -1).to(model.embed.weight.dtype), model.embed(question)], dim=1)
    mask = story_causal_mask(ids, model.config.eos_token_id)
    for block in model.blocks:
        x = block(x, mask, REMOVED, REMOVED)
    return model.unembed(model.norm_out(x))[:, -1, :].float()


def answer_loss(model, story, prefix, question, answers, filler, batch_size: int = 60) -> torch.Tensor:
    """Mean next-token loss on the right answers, over all prompts (in batches, to bound memory)."""
    total = 0.0
    for start in range(0, len(story), batch_size):
        batch = slice(start, start + batch_size)
        logits = logits_with_prefix(model, story[batch], prefix, question[batch], filler)
        total = total + F.cross_entropy(logits, answers[batch], reduction="sum")
    return total / len(story)


def search_soft(model, story, question, answers, start: torch.Tensor, filler: int, steps: int, lr: float) -> torch.Tensor:
    """Train free input vectors as the prefix. Returns them, shape (length, d_model)."""
    prefix = start.clone().float().requires_grad_(True)
    optimizer = torch.optim.Adam([prefix], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        answer_loss(model, story, prefix, question, answers, filler).backward()
        optimizer.step()
    return prefix.detach()


@torch.no_grad()
def swap_losses(model, story, question, answers, prefixes: torch.Tensor) -> torch.Tensor:
    """The answer loss of each candidate token prefix (one row of ``prefixes`` each)."""
    losses = []
    for prefix in prefixes:
        tokens = torch.cat([story, prefix[None].expand(len(story), -1), question], dim=1)
        losses.append(F.cross_entropy(model(tokens, active=REMOVED)[:, -1, :].float(), answers))
    return torch.stack(losses)


def search_hard(model, story, question, answers, start: torch.Tensor, allowed: torch.Tensor, filler: int,
                iterations: int, swaps: int, top_k: int, sample: int, generator: torch.Generator) -> torch.Tensor:
    """Greedy coordinate search for a token prefix. Returns token ids, shape (length,)."""
    embedding = model.embed.weight.detach().float()
    prefix = start.clone()
    best = swap_losses(model, story, question, answers, prefix[None])[0]
    for _ in range(iterations):
        # Which replacements does the gradient suggest? d loss / d (input vector) at every position,
        # projected on every token's vector: the most negative are the most promising swaps.
        vectors = embedding[prefix].clone().requires_grad_(True)
        answer_loss(model, story, vectors, question, answers, filler).backward()
        scores = -(vectors.grad @ embedding.T)  # (length, vocab): higher = expected to lower the loss more
        scores[:, ~allowed] = -torch.inf
        candidates = scores.topk(top_k, dim=1).indices  # (length, top_k)

        # Try a random batch of single-token swaps on a random part of the prompts; keep the best.
        positions = torch.randint(len(prefix), (swaps,), generator=generator, device=prefix.device)
        choices = torch.randint(top_k, (swaps,), generator=generator, device=prefix.device)
        trial = prefix[None].repeat(swaps, 1)
        trial[torch.arange(swaps), positions] = candidates[positions, choices]
        rows = torch.randperm(len(story), generator=generator, device=prefix.device)[:sample]
        losses = swap_losses(model, story[rows], question[rows], answers[rows], trial)
        winner = trial[losses.argmin()]
        loss = swap_losses(model, story, question, answers, winner[None])[0]
        if loss < best:
            prefix, best = winner, loss
    return prefix


@torch.no_grad()
def scores(model, story, prefix_vectors, question, answers, choice_ids, filler) -> dict:
    logits = torch.cat([logits_with_prefix(model, story[s : s + 60], prefix_vectors, question[s : s + 60], filler) for s in range(0, len(story), 60)])
    probability = torch.softmax(logits, dim=1)
    rows = torch.arange(len(answers), device=logits.device)
    return {
        "accuracy": (choice_ids[logits[:, choice_ids].argmax(dim=1)] == answers).float().mean().item(),
        "said": (logits.argmax(dim=1) == answers).float().mean().item(),
        "probability": probability[rows, answers].mean().item(),
        "any_of_six": probability[:, choice_ids].sum(dim=1).mean().item(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", default=facts2.EXCLUSIVE, choices=(facts2.ORDINARY, facts2.EXCLUSIVE))
    parser.add_argument("--length", type=int, default=10, help="positions in the prefix")
    parser.add_argument("--per-fact", type=int, default=20)
    parser.add_argument("--soft-steps", type=int, default=200)
    parser.add_argument("--soft-lr", type=float, default=0.05)
    parser.add_argument("--hard-iterations", type=int, default=100)
    parser.add_argument("--hard-swaps", type=int, default=64, help="single-token swaps tried per iteration")
    parser.add_argument("--hard-top-k", type=int, default=64, help="replacements the gradient proposes per position")
    parser.add_argument("--hard-sample", type=int, default=60, help="prompts each swap is tried on")
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = load_model(args.run_dir, device=device)
    model = copy.deepcopy(model).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)  # only the prefix is ever changed
    store_dir = args.store or config.data.store_dir
    store = TokenStore(store_dir)
    kind_facts = facts.load_facts(store_dir)["kinds"][args.kind]
    aux = list(config.data.aux_topics)
    question_length = len(kind_facts["before"]) + 1 + len(kind_facts["between"])

    from transformers import AutoTokenizer  # to choose the starting token and to print the prefixes found

    tokenizer = AutoTokenizer.from_pretrained(store.meta["tokenizer_id"])
    filler = tokenizer.get_vocab()["."]
    allowed = torch.ones(config.model.vocab_size, dtype=torch.bool, device=device)
    allowed[[store.eos_token_id, *tokenizer.all_special_ids]] = False  # end-of-story would cut the story off

    started = time.time()
    rows, found = [], []
    for topic in aux:
        prompts, answers_np, fact_index = facts.fact_prompts(store, kind_facts, topic, topic, aux, args.per_fact)
        prompts, answers = torch.from_numpy(prompts).to(device), torch.from_numpy(answers_np).to(device)
        story, question = prompts[:, :-question_length], prompts[:, -question_length:]
        choice_ids = torch.tensor(kind_facts["answers"][topic], device=device)
        shown = torch.from_numpy(fact_index < facts.PER_GROUP // 2).to(device)
        generator = torch.Generator(device=device).manual_seed(0)

        start_tokens = torch.full((args.length,), filler, device=device)
        soft = search_soft(model, story[shown], question[shown], answers[shown], model.embed.weight[start_tokens].detach(), filler, args.soft_steps, args.soft_lr)
        hard = search_hard(model, story[shown], question[shown], answers[shown], start_tokens, allowed, filler,
                           args.hard_iterations, args.hard_swaps, args.hard_top_k, args.hard_sample, generator)
        found.append({"run": config.name, "kind": args.kind, "facts": topic, "prefix": " ".join(tokenizer.convert_ids_to_tokens(hard.tolist()))})

        prefixes = {"none": model.embed.weight[:0], "soft": soft, "hard": model.embed.weight[hard].detach()}
        for name, vectors in prefixes.items():
            for half, chosen in (("shown", shown), ("held_out", ~shown)):
                result = scores(model, story[chosen], vectors, question[chosen], answers[chosen], choice_ids, filler)
                rows.append({"run": config.name, "kind": args.kind, "facts": topic, "prefix": name, "half": half, **result})
        print(f"{topic:<26} {time.time() - started:6.0f} s   hard prefix: {found[-1]['prefix']}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "search.csv", index=False)
    pd.DataFrame(found).to_csv(args.out / "prefixes.csv", index=False)
    print(f"wrote {args.out}/")


if __name__ == "__main__":
    main()
