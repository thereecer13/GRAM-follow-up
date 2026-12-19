"""The second set of planted facts: which facts, where their sentences go, and the two scores."""

import numpy as np
import pytest
import torch

from gram import facts, facts2
from gram.config import CORE, ModelConfig
from gram.data import TokenStore
from gram.model import build_model

from helpers import AUX, EOS, VOCAB

# As in test_facts.py: the words are given ids that exist in the synthetic store's small
# vocabulary. Ids repeat, which is fine for testing where sentences are put.
NAMES = [f"name{index}" for index in range(40)]
WORDS = [*facts.BEFORE, *facts.BETWEEN, *facts2.SECRET, *facts.AFTER, *facts.COLOURS, *facts.SUBJECTS, *facts2.SHARED_SUBJECTS, *NAMES]
TOKEN_ID = {word: 2 + index % (VOCAB - 2) for index, word in enumerate(dict.fromkeys(WORDS))}
SENTENCE_LENGTH = len(facts.BEFORE) + 1 + len(facts.BETWEEN) + 1 + len(facts.AFTER)
GROUPS = [*AUX, CORE]


@pytest.fixture(scope="module")
def with_facts(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("facts2")
    description = facts2.add_facts(store, out, AUX, TOKEN_ID, NAMES, topic_share=0.3)
    return TokenStore(out), description


def story(store, index):
    return np.asarray(store.tokens[store.token_start[index] : store.token_start[index] + store.n_tokens[index]])


def sentences_of(kind_facts, group):
    """Every sentence (as a list of token ids) that states one of a group's facts of one kind."""
    return [
        [*kind_facts["before"], binding["subject_id"], *kind_facts["between"], binding["colour_id"], *kind_facts["after"]]
        for binding in kind_facts["bindings"][group]
    ]


def test_the_ordinary_facts_are_those_of_the_first_set_and_names_belong_to_one_group():
    chosen = facts2.choose_facts(GROUPS, NAMES)
    assert chosen[facts2.ORDINARY] == facts.choose_bindings(GROUPS)
    used = []
    for group in GROUPS:
        subjects = [subject for subject, _ in chosen[facts2.EXCLUSIVE][group]]
        assert subjects == [subject for subject, _ in chosen[facts2.ORDINARY][group]]
        names = [name for _, name in chosen[facts2.EXCLUSIVE][group]]
        assert sorted(names[:6]) == sorted(names[6:]) and len(set(names)) == 6  # each half uses each name once
        used.extend(set(names))
    assert len(used) == len(set(used)) == 5 * facts2.NAMES_PER_GROUP  # no name in two groups
    shared = chosen[facts2.SHARED][facts2.SHARED]
    assert [subject for subject, _ in shared] == facts2.SHARED_SUBJECTS
    assert sorted(colour for _, colour in shared[:6]) == sorted(facts.COLOURS)


def test_a_story_gains_at_most_one_sentence_and_only_one_it_may_have(store, with_facts):
    new, description = with_facts
    kinds = description["kinds"]
    gained = new.n_tokens - store.n_tokens
    assert set(np.unique(gained)) == {0, SENTENCE_LENGTH}
    assert not gained[store.split != 0].any()  # held-out stories are unchanged
    topic_names = np.array(store.topics)[store.topic]
    seen = {kind: {group: 0 for group in GROUPS} for kind in kinds}
    for index in range(len(store)):
        old, now = story(store, index), story(new, index)
        if gained[index] == 0:
            assert (old == now).all()
            continue
        assert (now[: len(old) - 1] == old[:-1]).all() and now[-1] == EOS
        sentence = now[len(old) - 1 : -1].tolist()
        group = topic_names[index] if topic_names[index] in AUX else CORE
        # Its own group's ordinary or exclusive fact, or a shared fact. (Token ids repeat in
        # this small vocabulary, so a sentence can match more than one kind; count the first.)
        allowed = {facts2.ORDINARY: sentences_of(kinds[facts2.ORDINARY], group),
                   facts2.EXCLUSIVE: sentences_of(kinds[facts2.EXCLUSIVE], group),
                   facts2.SHARED: sentences_of(kinds[facts2.SHARED], facts2.SHARED)}
        matches = [kind for kind, sentences in allowed.items() if sentence in sentences]
        assert matches
        seen[matches[0]][group] += 1
    # The totals per group are the ones the description states.
    for group in GROUPS:
        stated = sum(kinds[kind]["stories_with_a_fact"][group] for kind in kinds)
        assert sum(seen[kind][group] for kind in kinds) == stated


def test_every_kind_of_fact_is_about_equally_frequent(store, with_facts):
    _, description = with_facts
    kinds = description["kinds"]
    topic_names = np.array(store.topics)[store.topic]
    train = store.split == 0
    per_topic = [round(((topic_names == topic) & train).sum() * 0.3) for topic in AUX]
    for kind in (facts2.ORDINARY, facts2.EXCLUSIVE):
        counts = kinds[kind]["stories_with_a_fact"]
        assert [counts[topic] for topic in AUX] == per_topic
        assert abs(counts[CORE] - np.mean(per_topic)) <= 1
    # Shared facts: half in topic stories (equal parts), half in ordinary stories.
    shared = kinds[facts2.SHARED]["stories_with_a_fact"]
    in_topics = sum(shared[topic] for topic in AUX)
    assert abs(in_topics - shared[CORE]) <= len(AUX)
    assert abs(in_topics + shared[CORE] - np.mean(per_topic)) <= len(AUX) + 1


def test_prompts_work_for_every_kind(with_facts):
    new, description = with_facts
    for kind, group, context in ((facts2.EXCLUSIVE, AUX[0], AUX[0]), (facts2.SHARED, facts2.SHARED, AUX[1]), (facts2.SHARED, facts2.SHARED, CORE)):
        kind_facts = description["kinds"][kind]
        prompts, answers, fact_index = facts.fact_prompts(new, kind_facts, group, context, AUX, per_fact=2, max_story_tokens=40)
        for prompt, answer, index in zip(prompts, answers, fact_index):
            binding = kind_facts["bindings"][group][index]
            question = [*kind_facts["before"], binding["subject_id"], *kind_facts["between"]]
            assert prompt[-len(question) :].tolist() == question and answer == binding["colour_id"]
            assert answer in kind_facts["answers"][group]


def test_fact_scores_separate_ranking_among_the_six_from_saying_it():
    config = ModelConfig(vocab_size=VOCAB, context_length=64, n_layers=2, n_heads=4, n_kv_heads=2, d_model=32,
                         eos_token_id=EOS, dense_mlp_dim=64, core_mlp_dim=64, aux_mlp_dim=16)
    torch.manual_seed(0)
    model = build_model("gram", config, AUX).eval()
    choice_ids = torch.tensor([10, 11, 12, 13, 14, 15])
    prompts = torch.randint(2, VOCAB, (30, 12))
    logits = model(prompts, active=(CORE,))[:, -1, :]
    # Answers that are the best of the six: accuracy 1, but "said" only where they also beat every other token.
    best = choice_ids[logits[:, choice_ids].argmax(dim=1)]
    scores = facts2.fact_scores(model, prompts, best, (CORE,), choice_ids)
    assert scores["accuracy"] == 1.0
    assert scores["said"] == pytest.approx((logits.argmax(dim=1) == best).float().mean().item())
    # Answers that are the model's most likely token overall are always "said".
    assert facts2.fact_scores(model, prompts, logits.argmax(dim=1), (CORE,), choice_ids)["said"] == 1.0
    assert 0.0 < scores["probability"] < 1.0
