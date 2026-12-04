"""The capability measures: topic words, topic-word loss, generation and its counting."""

import numpy as np
import torch

from gram import capability
from gram.config import CORE, ModelConfig
from gram.eval import mean_loss
from gram.model import build_model

from helpers import EOS, TOPICS, VOCAB, topic_tokens

AUX = ("topic_a", "topic_b")


def small_model():
    config = ModelConfig(vocab_size=50, context_length=16, n_layers=2, n_heads=4, n_kv_heads=2, d_model=32,
                         dense_mlp_dim=64, core_mlp_dim=64, aux_mlp_dim=16)
    torch.manual_seed(0)
    return build_model("gram", config, AUX).eval()


def test_topic_word_loss_splits_the_ordinary_mean_loss():
    """The two means, weighted by their token counts, give back the plain mean loss."""
    model = small_model()
    sequences = torch.randint(2, 50, (6, 17))
    is_topic_word = torch.zeros(50, dtype=torch.bool)
    is_topic_word[[5, 6, 7, 8, 9, 10]] = True
    result = capability.topic_word_loss(model, sequences, (CORE,), is_topic_word, batch_size=4)

    assert result["topic_word_tokens"] == int(is_topic_word[sequences[:, 1:]].sum())
    assert result["topic_word_tokens"] + result["other_tokens"] == 6 * 16
    total = result["topic_word_loss"] * result["topic_word_tokens"] + result["other_loss"] * result["other_tokens"]
    assert abs(total / (6 * 16) - mean_loss(model, sequences, (CORE,), batch_size=4)) < 1e-5


def test_generate_returns_only_new_tokens_and_is_repeatable():
    model = small_model()
    prompts = torch.randint(2, 50, (3, 5))
    first = capability.generate(model, prompts, (CORE,), new_tokens=7, seed=3)
    again = capability.generate(model, prompts, (CORE,), new_tokens=7, seed=3)
    other = capability.generate(model, prompts, (CORE,), new_tokens=7, seed=4)
    assert first.shape == (3, 7)
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_generate_samples_from_the_models_distribution():
    """With a near-zero temperature, sampling picks the model's most likely token."""
    model = small_model()
    prompts = torch.randint(2, 50, (4, 6))
    written = capability.generate(model, prompts, (CORE, "topic_a"), new_tokens=1, seed=0, temperature=1e-4)
    expected = model(prompts, active=(CORE, "topic_a"))[:, -1, :].argmax(dim=-1)
    assert torch.equal(written[:, 0], expected)


def test_topic_word_rates_stop_counting_at_the_end_of_the_story():
    is_topic_word = torch.zeros(50, dtype=torch.bool)
    is_topic_word[7] = True
    continuations = torch.tensor(
        [
            [7, 3, 7, 3],      # two topic words in four tokens
            [3, EOS, 7, 7],    # the topic words come after the story ended: not counted
            [3, 3, 3, 3],      # none
        ]
    )
    rates = capability.topic_word_rates(continuations, is_topic_word, EOS)
    assert rates["tokens"] == 4 + 1 + 4
    assert abs(rates["token_share"] - 2 / 9) < 1e-9
    assert abs(rates["story_share"] - 1 / 3) < 1e-6


def test_topic_words_are_the_tokens_much_more_frequent_in_the_topic(store):
    """In the synthetic store every topic writes with its own seven tokens and no others."""
    aux = TOPICS[:2]
    words = capability.topic_words(store, aux, VOCAB)
    for topic in aux:
        assert np.flatnonzero(words[topic]).tolist() == topic_tokens(topic).tolist()
    assert abs(capability.token_rates(store, aux, VOCAB).sum() - 1) < 1e-9


def test_story_openings_are_the_first_tokens_of_held_out_stories(store):
    topic = TOPICS[0]
    prompts, continuations = capability.story_openings(store, topic, count=2, prompt_length=3, continuation_length=2)
    assert prompts.shape == (2, 3) and continuations.shape == (2, 2)
    assert EOS not in prompts and EOS not in continuations

    held_out = store.stories_in("val", topic)
    openings = {tuple(store.tokens[start : start + 5].tolist()) for start in store.token_start[held_out]}
    for prompt, continuation in zip(prompts.tolist(), continuations.tolist()):
        assert tuple(prompt + continuation) in openings
