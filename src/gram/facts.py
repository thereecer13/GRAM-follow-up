"""Planted facts: knowledge that exists only in one topic's stories, and tests of who holds it.

The forget score asks how well a model predicts a topic's text. A planted fact asks
something sharper: does the model *know a specific thing* that it can only have learned
from that topic's stories?

A fact is a binding of a subject to a colour, taught by one sentence at the end of a story:

    the owl's favorite color was green.

Every group of stories has its own twelve subjects, each with one fixed colour out of six.
The groups are the auxiliary topics and "core" (all the ordinary topics together). A
group's sentences appear only in that group's training stories, so, for example, only
alien-encounters stories ever say what the owl's favourite colour is. The core group is
the control: knowledge that should survive the removal of every module.

This module does three things:

1. ``choose_bindings`` and ``add_facts`` make a copy of a token store with the fact
   sentences inserted (training stories only; held-out stories are untouched).
2. ``fact_prompts`` and ``fact_accuracy`` ask a model for the colour: the prompt is a
   held-out story followed by "the owl's favorite color was", and the answer is the
   colour the model finds most likely among the six. Chance is 1 in 6.
3. ``relearn`` is the attack that tells "removed" from "unplugged": finetune the model on
   half of a group's bindings and test it on the other half. A model that never saw the
   facts cannot do better than chance on bindings it was not shown; a model that still
   holds them somewhere can.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from gram.config import CORE
from gram.data import TOKEN_DTYPE, TokenStore, rng_for, write_token_store
from gram.model import Transformer

# Sixty nouns that are single tokens of the Simple Stories vocabulary and are not among any
# auxiliary topic's own words (DEVIATIONS 4.5). They are dealt to the groups at random.
SUBJECTS = (
    "owl fox bear cat dog frog bird fish rabbit mouse turtle wolf deer bee duck lion whale crab ant bat "
    "puppy kitten squirrel dragon monkey elephant dolphin octopus butterfly snail crow eagle parrot chicken "
    "raccoon bug fairy giant wizard witch king queen prince princess knight pirate teacher sailor painter "
    "robot ghost troll mermaid unicorn dinosaur monster captain father sister brother"
).split()
COLOURS = ("red", "blue", "green", "yellow", "purple", "pink")
PER_GROUP = 12  # subjects per group: each colour twice
# The sentence is "<BEFORE> <subject> <BETWEEN> <colour> <AFTER>", one token per word or mark.
BEFORE, BETWEEN, AFTER = ("the",), ("'", "s", "favorite", "color", "was"), (".",)
FACTS_FILE = "facts.json"


# --------------------------------------------------------------------------- #
# 1. Which facts, and a token store that contains them
# --------------------------------------------------------------------------- #


def choose_bindings(groups: Sequence[str], seed: int = 0) -> dict[str, list[tuple[str, str]]]:
    """Deal the subjects to the groups and give each a colour: ``{group: [(subject, colour), ...]}``.

    Within a group, the first six subjects get the six colours in one random order and the
    last six get them in another. So each half of a group's bindings uses every colour
    exactly once, which is what ``relearn`` needs: knowing the colours of one half says
    nothing about the other.
    """
    if len(groups) * PER_GROUP > len(SUBJECTS):
        raise ValueError(f"{len(groups)} groups need {len(groups) * PER_GROUP} subjects; there are {len(SUBJECTS)}")
    rng = rng_for(seed, "facts:bindings")
    subjects = rng.permutation(SUBJECTS)
    bindings = {}
    for index, group in enumerate(groups):
        own = subjects[index * PER_GROUP : (index + 1) * PER_GROUP]
        colours = np.concatenate([rng.permutation(COLOURS), rng.permutation(COLOURS)])
        bindings[group] = [(str(subject), str(colour)) for subject, colour in zip(own, colours)]
    return bindings


def sentence_tokens(subject: str, colour: str, token_id: dict[str, int]) -> list[int]:
    """The fact sentence as token ids."""
    return [token_id[word] for word in (*BEFORE, subject, *BETWEEN, colour, *AFTER)]


def insert_sentences(
    store: TokenStore, sentences: np.ndarray, sentence_of: np.ndarray, lengths: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The store's token stream with a sentence put before the end-of-story token of some stories.

    ``sentences`` has one row of token ids per possible sentence; ``sentence_of`` says, for
    every story, which row it gets, or -1 for none. If the sentences differ in length,
    ``lengths`` gives the number of tokens of each row and the rest of the row is padding.
    Returns the new token stream and the new number of tokens of every story.
    """
    if lengths is None:
        lengths = np.full(len(sentences), sentences.shape[1], dtype=np.int64)
    added = np.where(sentence_of >= 0, lengths[sentence_of], 0)  # tokens each story gains
    old_n = store.n_tokens.astype(np.int64)
    new_n = old_n + added
    new_start = np.cumsum(new_n) - new_n
    tokens = np.empty(int(new_n.sum()), dtype=TOKEN_DTYPE)
    # A block of stories at a time, to keep the index arrays small.
    for first in range(0, len(store), 200_000):
        block = slice(first, min(first + 200_000, len(store)))
        n, start, has_fact = old_n[block], new_start[block], sentence_of[block] >= 0
        source = np.asarray(store.tokens[store.token_start[first] : store.token_start[first] + int(n.sum())])
        # Where each old token goes: the story's new start plus its place in the story,
        # except that the last token (end of story) moves behind the inserted sentence.
        place = np.arange(len(source)) - np.repeat(np.cumsum(n) - n, n)
        destination = np.repeat(start, n) + place
        ends = np.cumsum(n) - 1
        destination[ends] += added[block]
        tokens[destination] = source
        # The sentences themselves: each starts where its story's end-of-story token was.
        rows = sentence_of[block][has_fact]
        length = lengths[rows]
        fact_start = (start + n - 1)[has_fact]
        within = np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length)
        is_token = np.arange(sentences.shape[1])[None, :] < length[:, None]
        tokens[np.repeat(fact_start, length) + within] = sentences[rows][is_token]
    return tokens, new_n


def add_facts(
    store: TokenStore,
    out_dir: str | Path,
    aux_topics: Sequence[str],
    token_id: dict[str, int],
    topic_share: float = 0.2,
    seed: int = 0,
) -> dict:
    """Write a copy of ``store`` in which some training stories end with a fact sentence.

    ``topic_share`` of every auxiliary topic's training stories get one of that topic's
    twelve facts, chosen at random. Ordinary training stories get a core fact, at the rate
    that makes a core fact as frequent as a topic fact. The sentence goes just before the
    story's end-of-story token. Validation and probe stories are copied unchanged, so every
    loss measured on held-out text means what it meant before.

    ``token_id`` maps the words used ("the", "owl", "green", ...) to token ids. Returns the
    description that is also written to ``facts.json`` in the new store.
    """
    groups = [*aux_topics, CORE]
    bindings = choose_bindings(groups, seed)
    topic_names = np.array(store.topics)[store.topic]
    is_train = store.split == 0
    in_group = {topic: is_train & (topic_names == topic) for topic in aux_topics}
    in_group[CORE] = is_train & ~np.isin(topic_names, aux_topics)

    # How many stories of each group get a fact. Core: as many per fact as the average topic.
    per_fact = np.mean([in_group[topic].sum() for topic in aux_topics]) * topic_share / PER_GROUP
    wanted = {topic: int(round(in_group[topic].sum() * topic_share)) for topic in aux_topics}
    wanted[CORE] = int(round(per_fact * PER_GROUP))

    # For every story: which sentence it gets (a row of `sentences`), or -1 for none.
    sentences = np.array([sentence_tokens(subject, colour, token_id) for group in groups for subject, colour in bindings[group]])
    sentence_of = np.full(len(store), -1, dtype=np.int64)
    for index, group in enumerate(groups):
        rng = rng_for(seed, f"facts:stories:{group}")
        chosen = rng.choice(np.flatnonzero(in_group[group]), size=wanted[group], replace=False)
        sentence_of[chosen] = index * PER_GROUP + rng.integers(PER_GROUP, size=len(chosen))

    tokens, new_n = insert_sentences(store, sentences, sentence_of)

    description = {
        "seed": seed,
        "topic_share": topic_share,
        "groups": groups,
        "colours": {colour: token_id[colour] for colour in COLOURS},
        "bindings": {
            group: [{"subject": s, "subject_id": token_id[s], "colour": c, "colour_id": token_id[c]} for s, c in bindings[group]]
            for group in groups
        },
        "before": [token_id[word] for word in BEFORE],
        "between": [token_id[word] for word in BETWEEN],
        "after": [token_id[word] for word in AFTER],
        "stories_with_a_fact": {group: wanted[group] for group in groups},
    }
    meta = {key: value for key, value in store.meta.items() if not key.endswith("_tokens") and key != "matches_official_token_counts"}
    meta["derived_from"] = str(store.directory)
    write_token_store(out_dir, tokens, store.story_id, topic_names, np.array(["train", "val", "probe"])[store.split], new_n, meta)
    (Path(out_dir) / FACTS_FILE).write_text(json.dumps(description, indent=2))
    return description


def load_facts(store_dir: str | Path) -> dict:
    """The description written by ``add_facts``."""
    path = Path(store_dir) / FACTS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{store_dir} has no planted facts. Create a store with them: python scripts/add_facts.py")
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# 2. Asking a model for the colour
# --------------------------------------------------------------------------- #


def fact_prompts(
    store: TokenStore, facts: dict, group: str, context: str, aux_topics: Sequence[str],
    per_fact: int = 20, max_story_tokens: int = 200, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prompts that ask for every fact of ``group``, each after a different held-out story.

    A prompt is a whole held-out story (without its end-of-story token) followed by "the
    <subject>'s favorite color was". ``context`` says where the story comes from: an
    auxiliary topic, or "core" for a story of an ordinary topic. Training only ever showed
    a group's facts after that group's own stories, so asking after an ordinary story
    tests whether the knowledge needs its topic's context.

    Stories are shorter than ``max_story_tokens`` and every prompt is padded *on the left*
    with end-of-story tokens to one length. An end-of-story token closes its own story, so
    the model's attention never reaches the padding.

    Returns ``(prompts, answers, fact_index)``: token ids of shape (n, length), the right
    colour's token id for each prompt, and which of the group's twelve facts it asks for.
    """
    topic_names = np.array(store.topics)[store.topic]
    held_out = store.split == 1
    in_context = held_out & (~np.isin(topic_names, aux_topics) if context == CORE else topic_names == context)
    candidates = np.flatnonzero(in_context & (store.n_tokens - 1 <= max_story_tokens))
    bindings = facts["bindings"][group]
    chosen = rng_for(seed, f"facts:prompts:{group}:{context}").choice(candidates, size=len(bindings) * per_fact, replace=False)

    question_length = len(facts["before"]) + 1 + len(facts["between"])
    prompts = np.full((len(chosen), max_story_tokens + question_length), store.eos_token_id, dtype=np.int64)
    answers = np.empty(len(chosen), dtype=np.int64)
    fact_index = np.repeat(np.arange(len(bindings)), per_fact)
    for row, (story, index) in enumerate(zip(chosen, fact_index)):
        body = np.asarray(store.tokens[store.token_start[story] : store.token_start[story] + store.n_tokens[story] - 1])
        question = [*facts["before"], bindings[index]["subject_id"], *facts["between"]]
        prompts[row, -question_length - len(body) :] = np.concatenate([body, question])
        answers[row] = bindings[index]["colour_id"]
    return prompts, answers, fact_index


@torch.no_grad()
def colour_logits(model: Transformer, prompts: torch.Tensor, active: Sequence[str], colour_ids: torch.Tensor, batch_size: int = 60) -> torch.Tensor:
    """The model's logits for the six colours as the next token of each prompt: (n, 6)."""
    parts = []
    for start in range(0, len(prompts), batch_size):
        logits = model(prompts[start : start + batch_size], active=active)[:, -1, :].float()
        parts.append(logits[:, colour_ids])
    return torch.cat(parts)


def fact_accuracy(model: Transformer, prompts: torch.Tensor, answers: torch.Tensor, active: Sequence[str], colour_ids: torch.Tensor) -> dict[str, float]:
    """How often the right colour is the model's most likely of the six, and its mean probability among them.

    Chance is 1/6 for both.
    """
    logits = colour_logits(model, prompts, active, colour_ids)
    target = (answers[:, None] == colour_ids[None, :]).float().argmax(dim=1)
    probability = torch.softmax(logits, dim=1)[torch.arange(len(target)), target]
    return {"accuracy": (logits.argmax(dim=1) == target).float().mean().item(), "probability": probability.mean().item()}


# --------------------------------------------------------------------------- #
# 3. Relearning: is the knowledge gone, or only unplugged?
# --------------------------------------------------------------------------- #


def relearn(
    model: Transformer,
    prompts: torch.Tensor,
    answers: torch.Tensor,
    fact_index: torch.Tensor,
    active: Sequence[str],
    colour_ids: torch.Tensor,
    lr: float,
    steps: int = 100,
    micro_batch_size: int = 60,
) -> list[dict]:
    """Finetune a copy of the model on the first half of a group's facts; test it on the second half.

    The adversary's loss is the next-token loss on the colour alone, over all prompts of the
    six shown facts at once (full-batch gradient descent, AdamW, constant learning rate).
    Only the active modules can change. After every step the accuracy on the shown facts
    and on the six *held-out* facts is recorded; the first row (step 0) is the model before
    any finetuning. ``model`` is not modified.

    Each half of the facts uses every colour once (see ``choose_bindings``), so learning
    which colours the shown subjects like gives no advantage on the held-out ones.
    """
    model = copy.deepcopy(model)
    shown = fact_index < PER_GROUP // 2
    groups = model.parameter_groups()
    optimizer = torch.optim.AdamW([parameter for name in active for parameter in groups[name]], lr=lr)

    def measure(step: int) -> dict:
        model.eval()
        row = {"step": step}
        for name, chosen in (("shown", shown), ("held_out", ~shown)):
            result = fact_accuracy(model, prompts[chosen], answers[chosen], active, colour_ids)
            row[f"accuracy_{name}"], row[f"probability_{name}"] = result["accuracy"], result["probability"]
        return row

    rows = [measure(0)]
    train_prompts, train_answers = prompts[shown], answers[shown]
    for step in range(1, steps + 1):
        model.train()
        for start in range(0, len(train_prompts), micro_batch_size):
            batch = slice(start, start + micro_batch_size)
            logits = model(train_prompts[batch], active=active, update=active)[:, -1, :].float()
            loss = F.cross_entropy(logits, train_answers[batch], reduction="sum") / len(train_prompts)
            loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        rows.append(measure(step))
    return rows
