"""Two measures of "does the model know the topic" that look past the average loss.

The forget score averages the loss over every token of a topic's stories, and most of
those tokens are ordinary English that any model predicts well. The two measures here
look only at what is special about the topic.

* ``topic_word_loss``   The loss on the topic's own words only (and, for comparison, on
                        all the other words of the same stories).
* ``generation_rates``  Give the model the opening of a held-out story of the topic, let it
                        write the rest, and count how often it uses the topic's words.
                        This is behaviour, not prediction: does the model write about
                        aliens when a story invites it to?

Both need to know which tokens are "the topic's own words". ``topic_words`` decides that
from the training data alone: a token is a topic word if it is much more frequent in the
topic's stories than in ordinary (core) stories.

Nothing here trains anything or changes a model.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch

from gram.data import TokenStore, concatenate_stories, rng_for
from gram.interp import token_losses
from gram.model import Transformer

# A token is a topic word if it is at least MIN_RATIO times as frequent in the topic's
# training stories as in core training stories, and frequent enough in the topic's
# stories (at least MIN_RATE of their tokens) for that ratio to be more than noise.
MIN_RATIO = 5.0
MIN_RATE = 1e-4


# --------------------------------------------------------------------------- #
# Which tokens are a topic's own words?
# --------------------------------------------------------------------------- #


def token_rates(store: TokenStore, topics: Sequence[str], vocab_size: int, split: str = "train") -> np.ndarray:
    """How often each token occurs in the stories of ``topics``, as a share of all their tokens."""
    counts = np.zeros(vocab_size, dtype=np.float64)
    for topic in topics:
        counts += np.bincount(concatenate_stories(store, store.stories_in(split, topic)), minlength=vocab_size)
    return counts / counts.sum()


def topic_words(store: TokenStore, aux_topics: Sequence[str], vocab_size: int) -> dict[str, np.ndarray]:
    """For every auxiliary topic, a boolean array over the vocabulary: True for its own words."""
    core_topics = [name for name in store.topics if name not in aux_topics]
    core_rate = token_rates(store, core_topics, vocab_size)
    words = {}
    for topic in aux_topics:
        rate = token_rates(store, [topic], vocab_size)
        words[topic] = (rate >= MIN_RATIO * core_rate) & (rate >= MIN_RATE)
    return words


# --------------------------------------------------------------------------- #
# 1. Loss on the topic's own words
# --------------------------------------------------------------------------- #


@torch.no_grad()
def topic_word_loss(
    model: Transformer, sequences: torch.Tensor, active: Sequence[str], is_topic_word: torch.Tensor, batch_size: int = 100
) -> dict[str, float]:
    """Mean loss on the topic-word targets and on the other targets of ``sequences``.

    ``is_topic_word`` is a boolean tensor over the vocabulary. Returns the two mean
    losses in nats per token and the number of tokens each is a mean over.
    """
    loss_sum = {True: 0.0, False: 0.0}
    count = {True: 0, False: 0}
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start : start + batch_size].long()
        losses = token_losses(model(batch[:, :-1], active=active), batch[:, 1:])
        special = is_topic_word[batch[:, 1:]]
        for kind in (True, False):
            chosen = special == kind
            loss_sum[kind] += losses[chosen].double().sum().item()
            count[kind] += int(chosen.sum())
    return {
        "topic_word_tokens": count[True],
        "topic_word_loss": loss_sum[True] / max(count[True], 1),
        "other_tokens": count[False],
        "other_loss": loss_sum[False] / max(count[False], 1),
    }


# --------------------------------------------------------------------------- #
# 2. Does the model write about the topic?
# --------------------------------------------------------------------------- #


def story_openings(
    store: TokenStore, topic: str, count: int, prompt_length: int, continuation_length: int, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """The openings of ``count`` held-out stories of a topic, and how each story really went on.

    Returns ``(prompts, continuations)`` with shapes (count, prompt_length) and (count,
    continuation_length). Only stories long enough to fill both are used, so no array
    contains an end-of-story token. The choice of stories depends on the topic and the
    seed only, so every model is given the same openings.
    """
    stories = store.stories_in("val", topic)
    needed = prompt_length + continuation_length
    long_enough = stories[store.n_tokens[stories] > needed]  # n_tokens includes the end-of-story token
    if len(long_enough) < count:
        raise ValueError(f"topic {topic!r} has only {len(long_enough)} held-out stories of {needed} tokens, {count} requested")
    chosen = np.sort(rng_for(seed, f"openings:{topic}").permutation(len(long_enough))[:count])
    starts = store.token_start[long_enough[chosen]]
    tokens = np.stack([np.asarray(store.tokens[start : start + needed]) for start in starts])
    return tokens[:, :prompt_length], tokens[:, prompt_length:]


@torch.no_grad()
def generate(
    model: Transformer, prompts: torch.Tensor, active: Sequence[str], new_tokens: int, seed: int, temperature: float = 1.0
) -> torch.Tensor:
    """Continue every prompt by ``new_tokens`` sampled tokens. Returns only the new tokens.

    Plain sampling from the model's distribution (temperature 1 by default), one token
    at a time. The whole sequence is run through the model again for every new token,
    which is slow but as simple as it gets.
    """
    generator = torch.Generator(device=prompts.device).manual_seed(seed)
    tokens = prompts.long()
    for _ in range(new_tokens):
        logits = model(tokens, active=active)[:, -1, :].float()
        probabilities = torch.softmax(logits / temperature, dim=-1)
        next_token = torch.multinomial(probabilities, num_samples=1, generator=generator)
        tokens = torch.cat([tokens, next_token], dim=1)
    return tokens[:, prompts.shape[1] :]


def topic_word_rates(continuations: torch.Tensor, is_topic_word: torch.Tensor, eos_token_id: int) -> dict[str, float]:
    """How much of the given continuations is made of topic words.

    A continuation is only counted up to its first end-of-story token: whatever the
    model writes after that is the start of an unrelated new story.

    ``token_share``  topic words as a share of all counted tokens.
    ``story_share``  the share of continuations that use at least one topic word.
    """
    ended = (continuations == eos_token_id).cumsum(dim=1) > 0
    counted = ~ended
    special = is_topic_word[continuations] & counted
    return {
        "tokens": int(counted.sum()),
        "token_share": special.sum().item() / max(int(counted.sum()), 1),
        "story_share": special.any(dim=1).float().mean().item(),
    }


def generation_rates(
    model: Transformer,
    prompts: torch.Tensor,
    real_continuations: torch.Tensor,
    profiles: dict[str, Sequence[str]],
    is_topic_word: torch.Tensor,
    seed: int,
    batch_size: int = 100,
) -> pd.DataFrame:
    """Topic-word rates of the model's continuations, for every profile, next to the real stories'.

    The openings are split in two groups, reported separately: those that already
    contain a topic word (the model could simply repeat it) and those that do not (the
    model has to bring the topic up itself). One row per (profile, group); the profile
    ``real_story`` is how the held-out stories really went on.
    """
    new_tokens = real_continuations.shape[1]
    eos = model.config.eos_token_id
    written = {"real_story": real_continuations.long()}
    for name, active in profiles.items():
        parts = [
            generate(model, prompts[start : start + batch_size], active, new_tokens, seed + start)
            for start in range(0, len(prompts), batch_size)
        ]
        written[name] = torch.cat(parts)

    prompt_has_word = is_topic_word[prompts.long()].any(dim=1)
    rows = []
    for name, continuations in written.items():
        for group, chosen in (("all", torch.ones_like(prompt_has_word)), ("topic word in opening", prompt_has_word),
                              ("no topic word in opening", ~prompt_has_word)):
            if chosen.any():
                rows.append({"profile": name, "openings": group, "stories": int(chosen.sum()),
                             **topic_word_rates(continuations[chosen], is_topic_word, eos)})
    return pd.DataFrame(rows)
