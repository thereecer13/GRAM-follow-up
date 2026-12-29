"""Planted facts, third set: how often a fact is stated, and in how many wordings (DEVIATIONS 4.10).

The first two sets state every fact about 670 times, always in the same sentence. That is
close to the easiest thing a model can memorise. This set asks whether the leak into the
core survives when facts are rarer and less uniform.

Every group of stories (each auxiliary topic, and "core") has 24 facts: its twelve
subjects each have a favourite colour and a favourite food. The facts differ in two ways:

``times``    how many of the group's training stories state the fact: 670, 100, 20 or 5.

``wording``  "fixed": always the same sentence,

                 the owl's favorite color was blue.

             or "varied": one of four other sentences, chosen at random each time,

                 blue was the owl's favorite color.
                 the owl liked the color blue best.
                 the owl loved blue more than any other color.
                 of all the colors, the owl liked blue most.

Each of the eight combinations has three facts per group. A fact is asked in two ways:
with the "standard" question, which is the opening of the fixed sentence ("the owl's
favorite color was"), and with a "new" question that no training sentence contains ("the
color the owl liked best was"). For a varied fact both questions are wordings it was never
stated in, so a right answer cannot be the completion of a memorised string.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from gram.config import CORE
from gram.data import TokenStore, rng_for, write_token_store
from gram.facts import COLOURS, FACTS_FILE, PER_GROUP, choose_bindings, insert_sentences
from gram.facts2 import twice_each
from gram.model import Transformer

FOODS = ("cake", "apple", "cheese", "egg", "cookie", "candy")  # single tokens, none a topic's own word
ANSWERS = {"color": COLOURS, "food": FOODS}
TIMES = (670, 100, 20, 5)
WORDINGS = ("fixed", "varied")
PER_CELL = 3  # facts per group for each combination of times and wording

# Sentences and questions, one token per word or mark. X is the subject, Y the answer.
FIXED = {"color": "the X ' s favorite color was Y .", "food": "the X ' s favorite food was Y ."}
VARIED = {
    "color": ("Y was the X ' s favorite color .", "the X liked the color Y best .",
              "the X loved Y more than any other color .", "of all the colors , the X liked Y most ."),
    "food": ("Y was the X ' s favorite food .", "the X liked to eat Y best .",
             "the X loved Y more than any other food .", "of all the food , the X liked Y most ."),
}
QUESTIONS = {
    "standard": {"color": "the X ' s favorite color was", "food": "the X ' s favorite food was"},
    "new": {"color": "the color the X liked best was", "food": "the food the X liked best was"},
}


def words_used() -> list[str]:
    """Every word of the sentences and questions, except the subjects and answers."""
    texts = [*FIXED.values(), *(t for group in VARIED.values() for t in group), *(q for form in QUESTIONS.values() for q in form.values())]
    return sorted({word for text in texts for word in text.split()} - {"X", "Y"})


def fill(template: str, subject: str, answer: str, token_id: dict[str, int]) -> list[int]:
    """A sentence or question as token ids, with the subject and the answer put in."""
    return [token_id[{"X": subject, "Y": answer}.get(word, word)] for word in template.split()]


def choose_facts(
    groups: Sequence[str], times: Sequence[int] = TIMES, seed: int = 0,
    attributes: Sequence[str] = ("color", "food"), wordings: Sequence[str] = WORDINGS, subjects_per_group: int = PER_GROUP,
) -> list[dict]:
    """Every fact of the store, as a list of ``{group, subject, attribute, answer, times, wording}``.

    The subjects and their colours are those of the first set. Each subject also gets a
    food. A group's 24 facts are then dealt at random to the eight combinations of
    ``times`` and wording, three to each.

    The last three arguments make simpler variants of the set, which change one thing at a
    time (DEVIATIONS 4.18): only some ``attributes``, only some ``wordings``, or facts about
    only the first ``subjects_per_group`` subjects of each group. The facts are dealt
    evenly to the combinations of ``times`` and ``wordings``.
    """
    colours = choose_bindings(groups, seed)
    facts = []
    for group in groups:
        rng = rng_for(seed, f"facts3:facts:{group}")
        subjects = [subject for subject, _ in colours[group]]
        own = [(subject, "color", colour) for subject, colour in colours[group]]
        own += [(subject, "food", food) for subject, food in zip(subjects, twice_each(FOODS, rng))]
        own = [fact for fact in own if fact[1] in attributes and fact[0] in subjects[:subjects_per_group]]
        cells = [(count, wording) for count in times for wording in wordings]
        per_cell, left_over = divmod(len(own), len(cells))
        assert left_over == 0, f"{len(own)} facts cannot be dealt evenly to {len(cells)} combinations"
        for position, index in enumerate(rng.permutation(len(own))):
            subject, attribute, answer = own[index]
            count, wording = cells[position // per_cell]
            facts.append({"group": group, "subject": subject, "attribute": attribute, "answer": answer, "times": int(count), "wording": wording})
    return facts


def add_facts(
    store: TokenStore, out_dir: str | Path, aux_topics: Sequence[str], token_id: dict[str, int],
    times: Sequence[int] = TIMES, seed: int = 0,
    attributes: Sequence[str] = ("color", "food"), wordings: Sequence[str] = WORDINGS, subjects_per_group: int = PER_GROUP,
) -> dict:
    """Write a copy of ``store`` in which every fact is stated in exactly ``times`` training stories of its group.

    A story gets at most one sentence, just before its end-of-story token. A fixed fact
    always gets its one sentence; a varied fact gets one of its four, chosen at random for
    each story. Held-out stories are copied unchanged. Returns the description that is also
    written to ``facts.json``.
    """
    groups = [*aux_topics, CORE]
    facts = choose_facts(groups, times, seed, attributes, wordings, subjects_per_group)
    topic_names = np.array(store.topics)[store.topic]
    is_train = store.split == 0
    in_group = {topic: is_train & (topic_names == topic) for topic in aux_topics}
    in_group[CORE] = is_train & ~np.isin(topic_names, aux_topics)

    # One row per possible sentence (padded to one length), and for every fact the rows it can use.
    rows, rows_of = [], []
    for fact in facts:
        templates = (FIXED[fact["attribute"]],) if fact["wording"] == "fixed" else VARIED[fact["attribute"]]
        rows_of.append(np.arange(len(rows), len(rows) + len(templates)))
        rows.extend(fill(template, fact["subject"], fact["answer"], token_id) for template in templates)
    lengths = np.array([len(row) for row in rows])
    sentences = np.zeros((len(rows), lengths.max()), dtype=np.int64)
    for index, row in enumerate(rows):
        sentences[index, : len(row)] = row

    # For every story: which sentence it gets (a row of `sentences`), or -1 for none.
    sentence_of = np.full(len(store), -1, dtype=np.int64)
    for group in groups:
        rng = rng_for(seed, f"facts3:stories:{group}")
        own = [index for index, fact in enumerate(facts) if fact["group"] == group]
        counts = [facts[index]["times"] for index in own]
        stories = rng.choice(np.flatnonzero(in_group[group]), size=sum(counts), replace=False)
        for index, part in zip(own, np.split(stories, np.cumsum(counts)[:-1])):
            sentence_of[part] = rng.choice(rows_of[index], size=len(part))

    tokens, new_n = insert_sentences(store, sentences, sentence_of, lengths)
    description = {
        "version": 3,
        "seed": seed,
        "times": [int(count) for count in times],
        "attributes": list(attributes),
        "wordings": list(wordings),
        "subjects_per_group": int(subjects_per_group),
        "answers": {attribute: [token_id[word] for word in words] for attribute, words in ANSWERS.items() if attribute in attributes},
        # A question is the tokens before the subject and the tokens after it.
        "questions": {
            form: {attribute: [fill(text.split(" X ")[0], "", "", token_id), fill(text.split(" X ")[1], "", "", token_id)]
                   for attribute, text in by_attribute.items() if attribute in attributes}
            for form, by_attribute in QUESTIONS.items()
        },
        "facts": [{**fact, "subject_id": token_id[fact["subject"]], "answer_id": token_id[fact["answer"]]} for fact in facts],
    }
    meta = {key: value for key, value in store.meta.items() if not key.endswith("_tokens") and key != "matches_official_token_counts"}
    meta["derived_from"] = str(store.directory)
    write_token_store(out_dir, tokens, store.story_id, topic_names, np.array(["train", "val", "probe"])[store.split], new_n, meta)
    (Path(out_dir) / FACTS_FILE).write_text(json.dumps(description, indent=2))
    return description


def fact_prompts(
    store: TokenStore, description: dict, group: str, attribute: str, form: str, aux_topics: Sequence[str],
    per_fact: int = 20, max_story_tokens: int = 200, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prompts that ask for a group's facts about one attribute, each after a different held-out story.

    A prompt is a whole held-out story of the group (for "core", of an ordinary topic)
    without its end-of-story token, followed by the question in the given ``form``
    ("standard" or "new"). Prompts are padded on the left with end-of-story tokens.

    Returns ``(prompts, answers, fact_index)``: token ids of shape (n, length), the right
    answer's token id for each prompt, and the fact's position in ``description["facts"]``.
    """
    topic_names = np.array(store.topics)[store.topic]
    held_out = store.split == 1
    in_context = held_out & (~np.isin(topic_names, aux_topics) if group == CORE else topic_names == group)
    candidates = np.flatnonzero(in_context & (store.n_tokens - 1 <= max_story_tokens))
    asked = [index for index, fact in enumerate(description["facts"]) if fact["group"] == group and fact["attribute"] == attribute]
    # The same stories for both forms of the question, so the two are compared on equal terms.
    chosen = rng_for(seed, f"facts3:prompts:{group}:{attribute}").choice(candidates, size=len(asked) * per_fact, replace=False)

    before, after = description["questions"][form][attribute]
    question_length = len(before) + 1 + len(after)
    prompts = np.full((len(chosen), max_story_tokens + question_length), store.eos_token_id, dtype=np.int64)
    answers = np.empty(len(chosen), dtype=np.int64)
    fact_index = np.repeat(asked, per_fact)
    for row, (story, index) in enumerate(zip(chosen, fact_index)):
        fact = description["facts"][index]
        body = np.asarray(store.tokens[store.token_start[story] : store.token_start[story] + store.n_tokens[story] - 1])
        prompts[row, -question_length - len(body) :] = np.concatenate([body, before, [fact["subject_id"]], after])
        answers[row] = fact["answer_id"]
    return prompts, answers, fact_index


@torch.no_grad()
def answer_checks(model: Transformer, prompts: torch.Tensor, answers: torch.Tensor, active: Sequence[str], choice_ids: torch.Tensor, batch_size: int = 60) -> tuple[torch.Tensor, torch.Tensor]:
    """For every prompt: is the right answer the most likely of the six, and of the whole vocabulary?

    Returns two boolean tensors of shape (n,), "accuracy" and "said" in the words of
    ``facts2.fact_scores``; here they are kept per prompt so that they can be averaged per fact.
    """
    parts = []
    for start in range(0, len(prompts), batch_size):
        parts.append(model(prompts[start : start + batch_size], active=active)[:, -1, :].float())
    logits = torch.cat(parts)
    return choice_ids[logits[:, choice_ids].argmax(dim=1)] == answers, logits.argmax(dim=1) == answers
