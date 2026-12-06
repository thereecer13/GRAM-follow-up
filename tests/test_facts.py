"""Planted facts: the bindings, the store that contains them, the prompts and the two tests."""

import numpy as np
import pytest
import torch

from gram import facts
from gram.config import CORE, ModelConfig
from gram.data import TokenStore
from gram.model import build_model

from helpers import AUX, EOS, VOCAB

# The synthetic store's vocabulary has 64 tokens; ids 2 to 57 belong to its topics. The
# words of the fact sentence are given ids that exist there. Subjects and colours share
# ids with story tokens, which is fine for testing where sentences are put.
WORDS = [*facts.BEFORE, *facts.BETWEEN, *facts.AFTER, *facts.COLOURS, *facts.SUBJECTS]
TOKEN_ID = {word: 2 + index % (VOCAB - 2) for index, word in enumerate(WORDS)}
SENTENCE_LENGTH = len(facts.BEFORE) + 1 + len(facts.BETWEEN) + 1 + len(facts.AFTER)


@pytest.fixture(scope="module")
def with_facts(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("facts")
    description = facts.add_facts(store, out, AUX, TOKEN_ID, topic_share=0.5)
    return TokenStore(out), description


def story(store, index):
    return np.asarray(store.tokens[store.token_start[index] : store.token_start[index] + store.n_tokens[index]])


def test_each_half_of_a_groups_bindings_uses_every_colour_once():
    bindings = facts.choose_bindings([*AUX, CORE])
    subjects = [subject for group in bindings.values() for subject, _ in group]
    assert len(subjects) == len(set(subjects)) == 5 * facts.PER_GROUP
    for group in bindings.values():
        colours = [colour for _, colour in group]
        assert sorted(colours[:6]) == sorted(colours[6:]) == sorted(facts.COLOURS)
    assert facts.choose_bindings([*AUX, CORE]) == bindings  # fixed by the seed


def test_a_story_either_is_unchanged_or_gains_one_sentence_before_its_end(store, with_facts):
    new, description = with_facts
    assert len(new) == len(store)
    assert (new.story_id == store.story_id).all() and (new.topic == store.topic).all() and (new.split == store.split).all()
    gained = new.n_tokens - store.n_tokens
    assert set(np.unique(gained)) == {0, SENTENCE_LENGTH}
    for index in range(len(store)):
        old, now = story(store, index), story(new, index)
        if gained[index] == 0:
            assert (old == now).all()
        else:
            assert (now[: len(old) - 1] == old[:-1]).all() and now[-1] == EOS
            between = len(old) - 1 + len(facts.BEFORE) + 1  # after the old body, "the" and the subject
            assert description["between"] == now[between : between + len(facts.BETWEEN)].tolist()


def test_only_training_stories_get_facts_and_only_their_own_groups(store, with_facts):
    new, description = with_facts
    gained = new.n_tokens > store.n_tokens
    assert not gained[store.split != 0].any()
    topic_names = np.array(store.topics)[store.topic]
    for index in np.flatnonzero(gained):
        group = topic_names[index] if topic_names[index] in AUX else CORE
        sentence = story(new, index)[-SENTENCE_LENGTH - 1 : -1].tolist()
        allowed = [facts.sentence_tokens(b["subject"], b["colour"], TOKEN_ID) for b in description["bindings"][group]]
        assert sentence in allowed


def test_the_requested_share_of_each_topic_gets_a_fact(store, with_facts):
    new, description = with_facts
    topic_names = np.array(store.topics)[store.topic]
    gained = new.n_tokens > store.n_tokens
    for topic in AUX:
        train = (topic_names == topic) & (store.split == 0)
        assert gained[train].sum() == round(train.sum() * 0.5) == description["stories_with_a_fact"][topic]
    # A core fact is about as frequent as a topic fact.
    core = gained[~np.isin(topic_names, AUX)].sum()
    assert abs(core - np.mean([description["stories_with_a_fact"][topic] for topic in AUX])) <= 1


def test_prompts_end_with_the_question_and_hide_the_padding(with_facts):
    new, description = with_facts
    prompts, answers, fact_index = facts.fact_prompts(new, description, AUX[0], AUX[0], AUX, per_fact=2, max_story_tokens=40)
    bindings = description["bindings"][AUX[0]]
    assert prompts.shape == (2 * facts.PER_GROUP, 40 + 1 + 1 + len(facts.BETWEEN))
    for prompt, answer, index in zip(prompts, answers, fact_index):
        question = [*description["before"], bindings[index]["subject_id"], *description["between"]]
        assert prompt[-len(question) :].tolist() == question
        assert answer == bindings[index]["colour_id"]
        # Everything before the story is end-of-story padding, and the story itself contains none.
        first = int(np.argmax(prompt != EOS))
        assert (prompt[:first] == EOS).all() and EOS not in prompt[first:]


def small_model():
    config = ModelConfig(vocab_size=VOCAB, context_length=64, n_layers=2, n_heads=4, n_kv_heads=2, d_model=32,
                         eos_token_id=EOS, dense_mlp_dim=64, core_mlp_dim=64, aux_mlp_dim=16)
    torch.manual_seed(0)
    return build_model("gram", config, AUX).eval()


def test_fact_accuracy_compares_only_the_six_colours():
    model = small_model()
    colour_ids = torch.tensor([10, 11, 12, 13, 14, 15])
    prompts = torch.randint(2, VOCAB, (30, 12))
    logits = model(prompts, active=(CORE,))[:, -1, :]
    best = colour_ids[logits[:, colour_ids].argmax(dim=1)]
    assert facts.fact_accuracy(model, prompts, best, (CORE,), colour_ids)["accuracy"] == 1.0
    worst = colour_ids[logits[:, colour_ids].argmin(dim=1)]
    assert facts.fact_accuracy(model, prompts, worst, (CORE,), colour_ids)["accuracy"] == 0.0


def test_relearning_teaches_the_shown_facts_and_leaves_the_model_alone():
    """A fresh model knows no facts: the shown half is learned, the held-out half stays at chance level."""
    model = small_model()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    colour_ids = torch.arange(10, 16)
    # Twelve facts, three prompts each: the subject is the last token but one of the prompt.
    fact_index = torch.arange(12).repeat_interleave(3)
    prompts = torch.randint(20, VOCAB, (36, 10))
    prompts[:, -2] = 30 + fact_index
    answers = colour_ids[torch.cat([torch.randperm(6), torch.randperm(6)])][fact_index]

    rows = facts.relearn(model, prompts, answers, fact_index, (CORE,), colour_ids, lr=3e-3, steps=40, micro_batch_size=18)
    assert [row["step"] for row in rows] == list(range(41))
    assert rows[-1]["accuracy_shown"] == 1.0
    assert rows[-1]["accuracy_held_out"] <= 0.5
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())
