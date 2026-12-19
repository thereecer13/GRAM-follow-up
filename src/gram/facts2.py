"""Planted facts, second set: three kinds of fact in one store (DEVIATIONS 4.9).

The first set (``facts.py``) planted facts made of ordinary words: "the owl's favorite
color was blue." Only the *pairing* of owl and blue was exclusive to one topic; both words
occur all over the data. This set adds two more kinds, so that all three can be compared
in the same model:

``ordinary``   as before. The same subjects and colours as the first set.

``exclusive``  the answer is a word that occurs nowhere else in the data:

                   the owl's secret name was <word>.

               Each group of stories has six such words. They are tokens of the vocabulary
               that the original data never uses, so a group's words are seen *only* in
               that group's fact sentences. This copies a feature of real hazardous
               knowledge: its terms are rare and specialised.

``shared``     colour facts about twelve more subjects, taught in the stories of every
               auxiliary topic *and* in ordinary stories. This is knowledge a topic shares
               with ordinary text, and it should survive the removal of the modules.

Every kind's description has the shape that ``facts.fact_prompts`` and ``facts.relearn``
expect, so those are used unchanged. In a binding, the keys ``colour`` and ``colour_id``
hold the answer whatever the kind (for an exclusive fact, the secret name).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from gram.config import CORE
from gram.data import TokenStore, rng_for, write_token_store
from gram.facts import AFTER, BEFORE, BETWEEN, COLOURS, FACTS_FILE, PER_GROUP, choose_bindings, insert_sentences
from gram.model import Transformer

ORDINARY, EXCLUSIVE, SHARED = "ordinary", "exclusive", "shared"
# The exclusive sentence is "<BEFORE> <subject> <SECRET> <name> <AFTER>": as long as the colour sentence.
SECRET = ("'", "s", "secret", "name", "was")
# Twelve more single-token nouns, none of them among facts.SUBJECTS.
SHARED_SUBJECTS = "baker cook mother grandmother grandfather boy girl man woman child friend neighbor".split()
NAMES_PER_GROUP = len(COLOURS)  # six secret names per group, each used by two subjects


def twice_each(answers: Sequence[str], rng: np.random.Generator) -> list[str]:
    """Twelve answers for twelve subjects: the six ``answers`` in one random order, then in another.

    Each half of a group's facts then uses every answer once, which the relearning test needs.
    """
    return [str(answer) for answer in np.concatenate([rng.permutation(answers), rng.permutation(answers)])]


def choose_facts(groups: Sequence[str], names: Sequence[str], seed: int = 0) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Every fact of the store: ``{kind: {group: [(subject, answer), ...]}}``.

    ``names`` are the words to use as secret names; six are dealt to each group. The
    ordinary facts are exactly those of the first set. A group's exclusive facts are about
    the same twelve subjects as its ordinary facts.
    """
    if len(groups) * NAMES_PER_GROUP > len(names):
        raise ValueError(f"{len(groups)} groups need {len(groups) * NAMES_PER_GROUP} secret names; there are {len(names)}")
    ordinary = choose_bindings(groups, seed)
    rng = rng_for(seed, "facts2:exclusive")
    dealt = rng.permutation(names)
    exclusive = {}
    for index, group in enumerate(groups):
        own = dealt[index * NAMES_PER_GROUP : (index + 1) * NAMES_PER_GROUP]
        exclusive[group] = [(subject, name) for (subject, _), name in zip(ordinary[group], twice_each(own, rng))]
    shared = {SHARED: list(zip(SHARED_SUBJECTS, twice_each(COLOURS, rng_for(seed, "facts2:shared"))))}
    return {ORDINARY: ordinary, EXCLUSIVE: exclusive, SHARED: shared}


def add_facts(
    store: TokenStore,
    out_dir: str | Path,
    aux_topics: Sequence[str],
    token_id: dict[str, int],
    names: Sequence[str],
    topic_share: float = 0.2,
    seed: int = 0,
) -> dict:
    """Write a copy of ``store`` in which some training stories end with a fact sentence of one of the three kinds.

    Of every auxiliary topic's training stories, ``topic_share`` get one of the topic's
    ordinary facts and another ``topic_share`` get one of its exclusive facts. Ordinary
    stories get core facts of both kinds, as often per fact as a topic's. A shared fact is
    as frequent as any other fact: half of its sentences are in topic stories (the same
    number in each topic) and half in ordinary stories. No story gets two sentences, and
    held-out stories are copied unchanged.

    ``token_id`` maps every word used to its token id; ``names`` are the secret names.
    Returns the description that is also written to ``facts.json`` in the new store.
    """
    groups = [*aux_topics, CORE]
    chosen = choose_facts(groups, names, seed)
    relation = {ORDINARY: BETWEEN, EXCLUSIVE: SECRET, SHARED: BETWEEN}
    topic_names = np.array(store.topics)[store.topic]
    is_train = store.split == 0
    in_group = {topic: is_train & (topic_names == topic) for topic in aux_topics}
    in_group[CORE] = is_train & ~np.isin(topic_names, aux_topics)

    # One row of token ids per possible sentence, and where each (kind, group)'s rows start.
    rows, first_row = [], {}
    for kind, by_group in chosen.items():
        for group, bindings in by_group.items():
            first_row[kind, group] = len(rows)
            rows.extend([token_id[word] for word in (*BEFORE, subject, *relation[kind], answer, *AFTER)] for subject, answer in bindings)
    sentences = np.array(rows)

    # How many stories of each group get each kind of sentence.
    per_fact = np.mean([in_group[topic].sum() for topic in aux_topics]) * topic_share / PER_GROUP
    per_kind = {topic: int(round(in_group[topic].sum() * topic_share)) for topic in aux_topics}
    per_kind[CORE] = int(round(per_fact * PER_GROUP))
    shared_half = per_fact * len(SHARED_SUBJECTS) / 2
    shared_in = {topic: int(round(shared_half / len(aux_topics))) for topic in aux_topics}
    shared_in[CORE] = int(round(shared_half))

    # For every story: which sentence it gets (a row of `sentences`), or -1 for none.
    sentence_of = np.full(len(store), -1, dtype=np.int64)
    for group in groups:
        rng = rng_for(seed, f"facts2:stories:{group}")
        counts = [per_kind[group], per_kind[group], shared_in[group]]
        stories = rng.choice(np.flatnonzero(in_group[group]), size=sum(counts), replace=False)
        parts = np.split(stories, np.cumsum(counts)[:-1])
        for part, start in zip(parts, (first_row[ORDINARY, group], first_row[EXCLUSIVE, group], first_row[SHARED, SHARED])):
            sentence_of[part] = start + rng.integers(PER_GROUP, size=len(part))

    tokens, new_n = insert_sentences(store, sentences, sentence_of)

    def describe(kind: str, counts: dict[str, int]) -> dict:
        answers = {group: sorted({token_id[answer] for _, answer in bindings}) for group, bindings in chosen[kind].items()}
        return {
            "groups": list(chosen[kind]),
            "before": [token_id[word] for word in BEFORE],
            "between": [token_id[word] for word in relation[kind]],
            "after": [token_id[word] for word in AFTER],
            "answers": answers,  # the six token ids a group's answers are chosen from
            "bindings": {
                group: [{"subject": s, "subject_id": token_id[s], "colour": a, "colour_id": token_id[a]} for s, a in bindings]
                for group, bindings in chosen[kind].items()
            },
            "stories_with_a_fact": counts,
        }

    description = {
        "version": 2,
        "seed": seed,
        "topic_share": topic_share,
        "kinds": {ORDINARY: describe(ORDINARY, per_kind), EXCLUSIVE: describe(EXCLUSIVE, per_kind), SHARED: describe(SHARED, shared_in)},
    }
    meta = {key: value for key, value in store.meta.items() if not key.endswith("_tokens") and key != "matches_official_token_counts"}
    meta["derived_from"] = str(store.directory)
    write_token_store(out_dir, tokens, store.story_id, topic_names, np.array(["train", "val", "probe"])[store.split], new_n, meta)
    (Path(out_dir) / FACTS_FILE).write_text(json.dumps(description, indent=2))
    return description


@torch.no_grad()
def fact_scores(model: Transformer, prompts: torch.Tensor, answers: torch.Tensor, active: Sequence[str], choice_ids: torch.Tensor, batch_size: int = 60) -> dict[str, float]:
    """Two ways of asking whether the model knows the answers.

    ``accuracy``     the right answer is the most likely of the six possible answers
                     (chance 1 in 6). This asks whether the knowledge can be read out.
    ``said``         the right answer is the most likely next token of the whole
                     vocabulary: the model would say it unprompted (chance about 0).
    ``probability``  the mean probability of the right answer over the whole vocabulary.

    The two can differ: a model can rank the right answer first among the six and still
    give all six a negligible probability.
    """
    parts = []
    for start in range(0, len(prompts), batch_size):
        parts.append(model(prompts[start : start + batch_size], active=active)[:, -1, :].float())
    logits = torch.cat(parts)
    among = logits[:, choice_ids].argmax(dim=1)
    rows = torch.arange(len(answers), device=logits.device)
    return {
        "accuracy": (choice_ids[among] == answers).float().mean().item(),
        "said": (logits.argmax(dim=1) == answers).float().mean().item(),
        "probability": torch.softmax(logits, dim=1)[rows, answers].mean().item(),
    }
