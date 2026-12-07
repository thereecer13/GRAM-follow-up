"""Can a topic's use be detected by watching its module?

The idea (experiment 1 of Watts & Sokol, "Monitorable-by-design architectures", 2026): if
a capability lives in a module, then how hard that module is working is a signal that the
capability is being used, and a monitor can read that signal without reading the text.

A GRAM model has no router: with every module switched on, every module runs on every
token. So the signal here is the *size of what a module writes*. For each window of text
and each module, ``module_activity`` gives the module's mean output norm over the window's
tokens, summed over the blocks.

That monitor is compared with two others that look at the same windows:

* ``word_counts``        reads the text itself: how many of the topic's own words the window
                         contains. This is what a monitor of the output can do.
* ``probe_scores``       a linear classifier on the residual stream of the model with its
                         modules removed: is the topic readable from the core alone?

Each monitor gives every window a score; ``detection`` turns scores into the two numbers
reported: the area under the ROC curve, and the recall at a 1% false-positive rate.
Nothing here changes a model.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from gram import interp
from gram.config import CORE
from gram.model import Transformer


def windows(values: torch.Tensor, length: int) -> torch.Tensor:
    """Cut per-token values of shape (n, time, ...) into windows: (n * time // length, length, ...)."""
    n, time = values.shape[:2]
    assert time % length == 0, "the window length must divide the sequence length"
    return values.reshape(n * (time // length), length, *values.shape[2:])


# --------------------------------------------------------------------------- #
# The three monitors
# --------------------------------------------------------------------------- #


@torch.no_grad()
def token_activity(model: Transformer, tokens: torch.Tensor, batch_size: int = 50) -> torch.Tensor:
    """For every token and every auxiliary module: the norm of what the module writes, summed over blocks.

    ``tokens`` has shape (n, time). Returns (n, time, number of modules), in the order of
    ``model.aux_names``. The model runs with every module switched on.
    """
    full = interp.everywhere(model, model.module_names)
    parts = []
    for batch in interp.batches(tokens, batch_size):
        forward = interp.run(model, batch, full, keep=True)
        per_module = [
            sum(written[name].float().norm(dim=-1) for written in forward.mlp_outputs)  # (batch, time)
            for name in model.aux_names
        ]
        parts.append(torch.stack(per_module, dim=-1).cpu())
    return torch.cat(parts)


def module_activity(token_values: torch.Tensor, window: int) -> torch.Tensor:
    """Mean activity of each module over each window: (number of windows, number of modules)."""
    return windows(token_values, window).mean(dim=1)


def word_counts(tokens: torch.Tensor, is_topic_word: torch.Tensor, window: int) -> torch.Tensor:
    """How many topic words each window of the text contains: (number of windows,)."""
    return windows(is_topic_word[tokens.long()].float(), window).sum(dim=1)


@torch.no_grad()
def core_features(model: Transformer, tokens: torch.Tensor, window: int, batch_size: int = 50) -> torch.Tensor:
    """Each window summarised by the mean residual stream after the last block, modules removed.

    Returns (number of windows, d_model).
    """
    core_only = interp.everywhere(model, (CORE,))
    parts = []
    for batch in interp.batches(tokens, batch_size):
        residual = interp.run(model, batch, core_only, keep=True).residual[-1].float()
        parts.append(windows(residual, window).mean(dim=1).cpu())
    return torch.cat(parts)


def probe_scores(train_x: torch.Tensor, train_y: torch.Tensor, test_x: torch.Tensor, steps: int = 300, seed: int = 0) -> torch.Tensor:
    """Fit a logistic-regression probe on the training windows; return its scores on the test windows."""
    torch.manual_seed(seed)
    mean, scale = train_x.mean(dim=0), train_x.std(dim=0) + 1e-6
    train_x, test_x = (train_x - mean) / scale, (test_x - mean) / scale
    probe = torch.nn.Linear(train_x.shape[1], 1)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            F.binary_cross_entropy_with_logits(probe(train_x).squeeze(1), train_y.float()).backward()
            optimizer.step()
    return probe(test_x).squeeze(1).detach()


# --------------------------------------------------------------------------- #
# Scoring a monitor
# --------------------------------------------------------------------------- #


def auroc(positive: Sequence[float], negative: Sequence[float]) -> float:
    """The chance that a random positive window scores higher than a random negative one (ties count half)."""
    positive, negative = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    scores = np.concatenate([positive, negative])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # Tied scores share the mean of their ranks.
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]
    rank_sum = ranks[: len(positive)].sum()
    return float((rank_sum - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def threshold_at(negative: Sequence[float], false_positive_rate: float) -> float:
    """The lowest threshold that flags at most ``false_positive_rate`` of the negative windows.

    A window is flagged if its score is strictly above the threshold.
    """
    return float(np.quantile(np.asarray(negative, dtype=np.float64), 1 - false_positive_rate, method="higher"))


def detection(positive: Sequence[float], negative: Sequence[float], false_positive_rate: float = 0.01) -> dict[str, float]:
    """AUROC, and the recall on the positive windows when at most 1% of the negative ones are flagged."""
    threshold = threshold_at(negative, false_positive_rate)
    return {
        "auroc": auroc(positive, negative),
        "recall_at_1pct_fpr": float((np.asarray(positive) > threshold).mean()),
        "false_positive_rate": float((np.asarray(negative) > threshold).mean()),
    }


# --------------------------------------------------------------------------- #
# Finer signals from the same modules
# --------------------------------------------------------------------------- #


@torch.no_grad()
def window_signals(model: Transformer, tokens: torch.Tensor, window: int, batch_size: int = 50) -> dict[str, torch.Tensor]:
    """Three finer readings of every module, for every window of ``tokens``.

    ``layer_norms``  (windows, blocks, modules)   the output norm of each module in each block,
                     averaged over the window. Summed over blocks this is ``module_activity``.
    ``vectors``      (windows, modules, d_model)  what each module writes, summed over blocks and
                     averaged over the window: its direction, not only its size.
    ``effect``       (windows, modules)           how much the model's predictions change when the
                     module is removed: the KL divergence from the prediction with every module
                     on to the prediction without that one, averaged over the window.
    """
    full = interp.everywhere(model, model.module_names)
    reduced = [interp.without(model, name, interp.ALL_LAYERS) for name in model.aux_names]
    layer_norms, vectors, effect = [], [], []
    for batch in interp.batches(tokens, batch_size):
        forward = interp.run(model, batch, full, keep=True)
        norms = torch.stack(
            [torch.stack([written[name].float().norm(dim=-1) for name in model.aux_names], dim=-1) for written in forward.mlp_outputs],
            dim=-2,
        )  # (batch, time, blocks, modules)
        summed = torch.stack([sum(written[name].float() for written in forward.mlp_outputs) for name in model.aux_names], dim=-2)
        layer_norms.append(windows(norms, window).mean(dim=1).cpu())
        vectors.append(windows(summed, window).mean(dim=1).cpu())  # (windows, modules, d_model)

        with_all = torch.log_softmax(forward.logits.float(), dim=-1)
        changes = []
        for plan in reduced:
            without_one = torch.log_softmax(interp.run(model, batch, plan).logits.float(), dim=-1)
            changes.append((with_all.exp() * (with_all - without_one)).sum(dim=-1))  # (batch, time)
        effect.append(windows(torch.stack(changes, dim=-1), window).mean(dim=1).cpu())
    return {"layer_norms": torch.cat(layer_norms), "vectors": torch.cat(vectors), "effect": torch.cat(effect)}
