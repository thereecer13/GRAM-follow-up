"""The monitoring measures: windows, the three monitors' scores, and how a monitor is scored."""

import numpy as np
import torch

from gram import interp, monitor
from gram.config import CORE, ModelConfig
from gram.model import build_model

AUX = ("topic_a", "topic_b")


def small_model():
    config = ModelConfig(vocab_size=50, context_length=16, n_layers=3, n_heads=4, n_kv_heads=2, d_model=32,
                         dense_mlp_dim=64, core_mlp_dim=64, aux_mlp_dim=16)
    torch.manual_seed(0)
    return build_model("gram", config, AUX).eval()


def test_windows_cut_each_sequence_into_consecutive_pieces():
    values = torch.arange(2 * 8).reshape(2, 8)
    cut = monitor.windows(values, 4)
    assert cut.tolist() == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]]


def test_token_activity_is_the_summed_output_norm_of_each_module():
    model = small_model()
    tokens = torch.randint(2, 50, (3, 16))
    activity = monitor.token_activity(model, tokens, batch_size=2)
    assert activity.shape == (3, 16, 2)

    forward = interp.run(model, tokens, interp.everywhere(model, model.module_names), keep=True)
    expected = sum(written["topic_b"].norm(dim=-1) for written in forward.mlp_outputs)
    assert torch.allclose(activity[:, :, 1], expected, atol=1e-5)
    assert torch.allclose(monitor.module_activity(activity, 8)[0], activity[0, :8].mean(dim=0), atol=1e-6)


def test_word_counts_count_topic_words_per_window():
    is_topic_word = torch.zeros(50, dtype=torch.bool)
    is_topic_word[7] = True
    tokens = torch.tensor([[7, 3, 7, 7, 3, 3, 3, 7]])
    assert monitor.word_counts(tokens, is_topic_word, 4).tolist() == [3.0, 1.0]


def test_core_features_come_from_the_model_without_its_modules():
    model = small_model()
    tokens = torch.randint(2, 50, (2, 16))
    features = monitor.core_features(model, tokens, window=16)
    residual = interp.run(model, tokens, interp.everywhere(model, (CORE,)), keep=True).residual[-1]
    assert features.shape == (2, 32)
    assert torch.allclose(features, residual.mean(dim=1), atol=1e-5)


def test_probe_separates_two_separable_groups():
    torch.manual_seed(0)
    low, high = torch.randn(200, 5) - 2, torch.randn(200, 5) + 2
    x, y = torch.cat([low, high]), torch.cat([torch.zeros(200), torch.ones(200)])
    scores = monitor.probe_scores(x[::2], y[::2], x[1::2])
    assert monitor.auroc(scores[y[1::2] == 1].numpy(), scores[y[1::2] == 0].numpy()) > 0.99


def test_auroc_on_known_cases():
    assert monitor.auroc([3, 4, 5], [0, 1, 2]) == 1.0
    assert monitor.auroc([0, 1, 2], [3, 4, 5]) == 0.0
    assert monitor.auroc([1, 1], [1, 1]) == 0.5           # all tied
    assert monitor.auroc([2, 0], [1, 1]) == 0.5           # one above, one below
    assert abs(monitor.auroc([1, 3], [0, 1, 2]) - (0.5 + 1 + 3) / 6) < 1e-12  # pairs counted by hand


def test_detection_keeps_the_false_positive_rate_at_or_below_the_target():
    rng = np.random.default_rng(0)
    negative, positive = rng.normal(0, 1, 1000), rng.normal(3, 1, 500)
    result = monitor.detection(positive, negative)
    assert result["false_positive_rate"] <= 0.01
    assert 0.5 < result["recall_at_1pct_fpr"] < 1.0
    # A monitor that gives every window the same score flags nothing.
    assert monitor.detection(np.ones(10), np.ones(100))["recall_at_1pct_fpr"] == 0.0


def test_window_signals_agree_with_the_simple_activity_and_with_a_direct_computation():
    model = small_model()
    tokens = torch.randint(2, 50, (3, 16))
    signals = monitor.window_signals(model, tokens, window=8, batch_size=2)
    assert signals["layer_norms"].shape == (6, 3, 2) and signals["vectors"].shape == (6, 2, 32) and signals["effect"].shape == (6, 2)

    # Summed over blocks, the per-block norms are the activity of scripts/monitor.py.
    activity = monitor.module_activity(monitor.token_activity(model, tokens), 8)
    assert torch.allclose(signals["layer_norms"].sum(dim=1), activity, atol=1e-5)

    # The effect of removing topic_a is the KL divergence between the two profiles' predictions.
    with_all = torch.log_softmax(model(tokens, active=(CORE, "topic_a", "topic_b")), dim=-1)
    without = torch.log_softmax(model(tokens, active=(CORE, "topic_b")), dim=-1)
    expected = monitor.windows((with_all.exp() * (with_all - without)).sum(dim=-1), 8).mean(dim=1)
    assert torch.allclose(signals["effect"][:, 0], expected, atol=1e-5)
    assert (signals["effect"] >= -1e-6).all()
