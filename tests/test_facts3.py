"""The third set of planted facts: how often each is stated, in which wordings, and the questions."""

from collections import Counter

import numpy as np
import pytest
import torch

from gram import facts, facts3
from gram.config import CORE, ModelConfig
from gram.data import TokenStore
from gram.model import build_model

from helpers import AUX, EOS, VOCAB

# As in test_facts.py: every word gets an id that exists in the synthetic store's small
# vocabulary. Ids repeat, which is fine for testing where sentences are put.
WORDS = [*facts3.words_used(), *facts.COLOURS, *facts3.FOODS, *facts.SUBJECTS]
TOKEN_ID = {word: 2 + index % (VOCAB - 2) for index, word in enumerate(WORDS)}
TIMES = (4, 3, 2, 1)  # small enough for the synthetic store
GROUPS = [*AUX, CORE]


@pytest.fixture(scope="module")
def with_facts(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("facts3")
    description = facts3.add_facts(store, out, AUX, TOKEN_ID, times=TIMES)
    return TokenStore(out), description


def story(store, index):
    return np.asarray(store.tokens[store.token_start[index] : store.token_start[index] + store.n_tokens[index]])


def test_every_group_has_three_facts_per_combination_and_the_first_sets_colours():
    chosen = facts3.choose_facts(GROUPS, TIMES)
    assert len(chosen) == len(GROUPS) * 24
    cells = Counter((fact["group"], fact["times"], fact["wording"]) for fact in chosen)
    assert len(cells) == len(GROUPS) * 8 and set(cells.values()) == {facts3.PER_CELL}
    colours = {(fact["group"], fact["subject"]): fact["answer"] for fact in chosen if fact["attribute"] == "color"}
    first_set = facts.choose_bindings(GROUPS)
    assert colours == {(group, subject): colour for group in GROUPS for subject, colour in first_set[group]}
    foods = [fact for fact in chosen if fact["attribute"] == "food"]
    assert len(foods) == len(colours) and all(fact["answer"] in facts3.FOODS for fact in foods)
    assert facts3.choose_facts(GROUPS, TIMES) == chosen  # fixed by the seed


def test_each_fact_is_stated_the_stated_number_of_times_in_its_own_groups_training_stories(store, with_facts):
    new, description = with_facts
    gained = new.n_tokens - store.n_tokens
    assert not gained[store.split != 0].any()  # held-out stories are unchanged
    topic_names = np.array(store.topics)[store.topic]
    # Every sentence a fact may be stated in, as token ids.
    allowed = {}
    for index, fact in enumerate(description["facts"]):
        templates = (facts3.FIXED[fact["attribute"]],) if fact["wording"] == "fixed" else facts3.VARIED[fact["attribute"]]
        for template in templates:
            allowed.setdefault((fact["group"], tuple(facts3.fill(template, fact["subject"], fact["answer"], TOKEN_ID))), []).append(index)
    per_group = Counter()
    for index in np.flatnonzero(gained):
        old, now = story(store, index), story(new, index)
        assert (now[: len(old) - 1] == old[:-1]).all() and now[-1] == EOS
        group = topic_names[index] if topic_names[index] in AUX else CORE
        assert (group, tuple(now[len(old) - 1 : -1].tolist())) in allowed  # one of its own group's sentences
        per_group[group] += 1
    # (Token ids repeat in this small vocabulary, so sentences of different facts can
    # coincide; the totals per group are what can be checked exactly.)
    for group in GROUPS:
        assert per_group[group] == facts3.PER_CELL * len(facts3.WORDINGS) * sum(TIMES)
    # Unchanged stories are identical.
    for index in np.flatnonzero(gained == 0)[:50]:
        assert (story(store, index) == story(new, index)).all()


def test_sentences_of_different_lengths_are_inserted_whole(store, with_facts):
    new, _ = with_facts
    gained = (new.n_tokens - store.n_tokens)[new.n_tokens != store.n_tokens]
    lengths = {len(text.split()) for text in [*facts3.FIXED.values(), *(t for group in facts3.VARIED.values() for t in group)]}
    assert set(np.unique(gained)) <= lengths and len(set(np.unique(gained))) > 1


def test_prompts_end_with_the_question_in_either_form(with_facts):
    new, description = with_facts
    for form in ("standard", "new"):
        prompts, answers, fact_index = facts3.fact_prompts(new, description, AUX[0], "color", form, AUX, per_fact=2, max_story_tokens=40)
        assert len(prompts) == 2 * 12  # twelve colour facts per group
        for prompt, answer, index in zip(prompts, answers, fact_index):
            fact = description["facts"][index]
            assert fact["group"] == AUX[0] and fact["attribute"] == "color" and answer == fact["answer_id"]
            question = facts3.fill(facts3.QUESTIONS[form]["color"], fact["subject"], "", TOKEN_ID)
            assert prompt[-len(question) :].tolist() == question
            first = int(np.argmax(prompt != EOS))
            assert (prompt[:first] == EOS).all() and EOS not in prompt[first:]
    # Both forms ask after the same stories.
    standard = facts3.fact_prompts(new, description, AUX[0], "color", "standard", AUX, per_fact=2, max_story_tokens=40)[0]
    new_form = facts3.fact_prompts(new, description, AUX[0], "color", "new", AUX, per_fact=2, max_story_tokens=40)[0]
    question = len(facts3.QUESTIONS["standard"]["color"].split())
    other = len(facts3.QUESTIONS["new"]["color"].split())
    assert (standard[:, -question - 5 : -question] == new_form[:, -other - 5 : -other]).all()


def test_the_new_question_is_in_no_training_sentence():
    for attribute, question in facts3.QUESTIONS["new"].items():
        for sentence in (facts3.FIXED[attribute], *facts3.VARIED[attribute]):
            assert question not in sentence


def test_answer_checks_agree_with_the_models_logits():
    config = ModelConfig(vocab_size=VOCAB, context_length=64, n_layers=2, n_heads=4, n_kv_heads=2, d_model=32,
                         eos_token_id=EOS, dense_mlp_dim=64, core_mlp_dim=64, aux_mlp_dim=16)
    torch.manual_seed(0)
    model = build_model("gram", config, AUX).eval()
    choice_ids = torch.tensor([10, 11, 12, 13, 14, 15])
    prompts = torch.randint(2, VOCAB, (30, 12))
    logits = model(prompts, active=(CORE,))[:, -1, :]
    best = choice_ids[logits[:, choice_ids].argmax(dim=1)]
    right, said = facts3.answer_checks(model, prompts, best, (CORE,), choice_ids)
    assert right.all() and (said == (logits.argmax(dim=1) == best)).all()
    right, said = facts3.answer_checks(model, prompts, logits.argmax(dim=1), (CORE,), choice_ids)
    assert said.all()


def test_variants_change_one_thing_and_the_default_is_unchanged():
    groups = [*AUX, CORE]
    default = facts3.choose_facts(groups)
    assert default == facts3.choose_facts(groups, attributes=("color", "food"), wordings=facts3.WORDINGS, subjects_per_group=12)

    # The first set's design: twelve colour facts per group, all stated 670 times in the fixed sentence.
    control = facts3.choose_facts(groups, times=(670,), attributes=("color",), wordings=("fixed",))
    assert len(control) == 12 * len(groups) and {(f["attribute"], f["times"], f["wording"]) for f in control} == {("color", 670, "fixed")}
    assert {(f["group"], f["subject"], f["answer"]) for f in control} == {(f["group"], f["subject"], f["answer"]) for f in default if f["attribute"] == "color"}

    # The same with a food for every subject as well, and with facts about three subjects only.
    two = facts3.choose_facts(groups, times=(670,), wordings=("fixed",))
    assert len(two) == 24 * len(groups) and {f["attribute"] for f in two} == {"color", "food"}
    few = facts3.choose_facts(groups, times=(670,), attributes=("color",), wordings=("fixed",), subjects_per_group=3)
    assert len(few) == 3 * len(groups)
    assert {(f["group"], f["subject"]) for f in few} <= {(f["group"], f["subject"]) for f in control}
