"""Tests for the remaining surface of groundingdino/util/utils.py.

APOPMeter and get_phrases_from_posmap are covered by
test_upstream_regressions.py, since both are tied to specific merged PRs. This
file covers the rest: state-dict cleaning, the sigmoid inverse, EMA, the
best-metric bookkeeping, device movement and the positional embedder.
"""

import argparse
from collections import OrderedDict

import numpy as np
import pytest
import torch

from groundingdino.util.utils import (
    BestMetricHolder,
    BestMetricSingle,
    Embedder,
    ModelEma,
    clean_state_dict,
    ensure_rng,
    get_embedder,
    get_raw_dict,
    inverse_sigmoid,
    random_boxes,
    renorm,
    stat_tensors,
    targets_to,
    to_device,
)


# ---------------------------------------------------------------------------
# clean_state_dict
# ---------------------------------------------------------------------------

def test_clean_state_dict_strips_the_dataparallel_prefix():
    raw = OrderedDict([("module.backbone.weight", torch.zeros(1)),
                       ("module.head.bias", torch.zeros(1))])
    cleaned = clean_state_dict(raw)
    assert list(cleaned) == ["backbone.weight", "head.bias"]


def test_clean_state_dict_leaves_unprefixed_keys_alone():
    raw = OrderedDict([("backbone.weight", torch.zeros(1))])
    assert list(clean_state_dict(raw)) == ["backbone.weight"]


def test_clean_state_dict_only_strips_the_leading_occurrence():
    raw = OrderedDict([("module.module.weight", torch.zeros(1))])
    assert list(clean_state_dict(raw)) == ["module.weight"]


def test_clean_state_dict_preserves_order_and_values():
    tensors = [torch.tensor([float(i)]) for i in range(3)]
    raw = OrderedDict((f"module.l{i}", t) for i, t in enumerate(tensors))
    cleaned = clean_state_dict(raw)
    assert list(cleaned) == ["l0", "l1", "l2"]
    for original, value in zip(tensors, cleaned.values()):
        assert torch.equal(original, value)


# ---------------------------------------------------------------------------
# inverse_sigmoid
# ---------------------------------------------------------------------------

def test_inverse_sigmoid_inverts_sigmoid():
    x = torch.tensor([-4.0, -1.0, 0.0, 1.0, 4.0])
    assert torch.allclose(inverse_sigmoid(x.sigmoid()), x, atol=1e-4)


def test_inverse_sigmoid_of_a_half_is_zero():
    assert inverse_sigmoid(torch.tensor([0.5])).item() == pytest.approx(0.0, abs=1e-6)


def test_inverse_sigmoid_clamps_instead_of_returning_infinity():
    """Inputs of exactly 0 and 1 would otherwise give -inf and +inf."""
    out = inverse_sigmoid(torch.tensor([0.0, 1.0]))
    assert torch.isfinite(out).all()
    assert out[0] < 0 < out[1]


def test_inverse_sigmoid_clamps_out_of_range_input():
    out = inverse_sigmoid(torch.tensor([-5.0, 5.0]))
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# renorm  (undo ImageNet normalisation)
# ---------------------------------------------------------------------------

def test_renorm_inverts_normalisation_for_a_single_image():
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    original = torch.rand(3, 8, 8)
    normalised = (original - mean) / std
    assert torch.allclose(renorm(normalised), original, atol=1e-5)


def test_renorm_handles_a_batch():
    out = renorm(torch.rand(4, 3, 8, 8))
    assert out.shape == (4, 3, 8, 8)


def test_renorm_rejects_wrong_dimensionality():
    with pytest.raises(AssertionError):
        renorm(torch.rand(8, 8))


def test_renorm_rejects_wrong_channel_count():
    with pytest.raises(AssertionError):
        renorm(torch.rand(4, 8, 8))


# ---------------------------------------------------------------------------
# get_raw_dict
# ---------------------------------------------------------------------------

def test_get_raw_dict_from_namespace():
    assert get_raw_dict(argparse.Namespace(lr=0.1, epochs=3)) == {"lr": 0.1, "epochs": 3}


def test_get_raw_dict_passes_dicts_through():
    payload = {"lr": 0.1}
    assert get_raw_dict(payload) is payload


def test_get_raw_dict_rejects_unknown_types():
    with pytest.raises(NotImplementedError):
        get_raw_dict(["not", "supported"])


# ---------------------------------------------------------------------------
# stat_tensors
# ---------------------------------------------------------------------------

def test_stat_tensors_reports_the_expected_summary():
    tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
    stats = stat_tensors(tensor)
    assert set(stats) == {"max", "min", "mean", "var", "std", "entropy"}
    assert stats["max"].item() == pytest.approx(4.0)
    assert stats["min"].item() == pytest.approx(1.0)
    assert stats["mean"].item() == pytest.approx(2.5)
    assert stats["std"].item() == pytest.approx(stats["var"].item() ** 0.5)


def test_stat_tensors_entropy_is_larger_for_a_flat_distribution():
    """Entropy here is the negative of the usual convention, so a uniform
    distribution gives the value closest to zero."""
    flat = stat_tensors(torch.zeros(8))["entropy"].item()
    peaked = stat_tensors(torch.tensor([0.0, 0.0, 0.0, 20.0]))["entropy"].item()
    assert flat < peaked


def test_stat_tensors_requires_a_1d_tensor():
    with pytest.raises(AssertionError):
        stat_tensors(torch.zeros(2, 2))


# ---------------------------------------------------------------------------
# to_device / targets_to
# ---------------------------------------------------------------------------

def test_to_device_walks_nested_containers():
    item = {"a": torch.zeros(2), "b": [torch.zeros(2), {"c": torch.zeros(2)}]}
    moved = to_device(item, "cpu")
    assert moved["a"].device.type == "cpu"
    assert moved["b"][1]["c"].device.type == "cpu"


def test_to_device_rejects_unsupported_containers():
    with pytest.raises(NotImplementedError):
        to_device({"a", "set"}, "cpu")


def test_targets_to_leaves_metadata_keys_untouched():
    targets = [{"boxes": torch.zeros(1, 4), "caption": "a cat", "tokens_positive": [[0, 3]]}]
    moved = targets_to(targets, "cpu")
    assert moved[0]["boxes"].device.type == "cpu"
    assert moved[0]["caption"] == "a cat", "strings must not be moved"
    assert moved[0]["tokens_positive"] == [[0, 3]]


# ---------------------------------------------------------------------------
# BestMetricSingle / BestMetricHolder
# ---------------------------------------------------------------------------

def test_best_metric_single_tracks_the_maximum():
    metric = BestMetricSingle(init_res=0.0, better="large")
    assert metric.update(0.5, ep=1) is True
    assert metric.update(0.3, ep=2) is False, "a worse result must not replace the best"
    assert metric.update(0.7, ep=3) is True
    assert metric.best_res == 0.7
    assert metric.best_ep == 3


def test_best_metric_single_can_track_the_minimum():
    metric = BestMetricSingle(init_res=1e9, better="small")
    assert metric.update(10.0, ep=1) is True
    assert metric.update(20.0, ep=2) is False
    assert metric.update(5.0, ep=3) is True
    assert metric.best_res == 5.0


def test_best_metric_single_rejects_an_unknown_direction():
    with pytest.raises(AssertionError):
        BestMetricSingle(better="sideways")


def test_best_metric_single_summary_and_repr():
    metric = BestMetricSingle()
    metric.update(0.9, ep=4)
    assert metric.summary() == {"best_res": 0.9, "best_ep": 4}
    assert "0.9" in str(metric)


def test_best_metric_holder_without_ema():
    holder = BestMetricHolder(use_ema=False)
    assert holder.update(0.5, epoch=1) is True
    assert holder.update(0.4, epoch=2) is False
    assert holder.summary() == {"best_res": 0.5, "best_ep": 1}


def test_best_metric_holder_keeps_ema_and_regular_apart():
    holder = BestMetricHolder(use_ema=True)
    holder.update(0.5, epoch=1, is_ema=False)
    holder.update(0.8, epoch=2, is_ema=True)
    summary = holder.summary()
    assert summary["regular_best_res"] == 0.5
    assert summary["ema_best_res"] == 0.8
    assert summary["all_best_res"] == 0.8, "the overall best spans both streams"


def test_best_metric_holder_repr_is_json():
    import json
    holder = BestMetricHolder(use_ema=False)
    holder.update(0.5, epoch=1)
    assert json.loads(repr(holder))["best_res"] == 0.5


# ---------------------------------------------------------------------------
# ModelEma
# ---------------------------------------------------------------------------

def _tiny_model(fill):
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(fill)
    return model


def test_model_ema_starts_as_a_copy():
    model = _tiny_model(1.0)
    ema = ModelEma(model, decay=0.9)
    assert torch.equal(ema.module.weight, model.weight)
    assert ema.module.weight is not model.weight, "must be a copy, not a reference"


def test_model_ema_moves_towards_the_live_model():
    ema = ModelEma(_tiny_model(0.0), decay=0.9)
    ema.update(_tiny_model(1.0))
    # 0.9 * 0 + 0.1 * 1
    assert ema.module.weight[0, 0].item() == pytest.approx(0.1, abs=1e-6)


def test_model_ema_repeated_updates_converge():
    ema = ModelEma(_tiny_model(0.0), decay=0.5)
    target = _tiny_model(1.0)
    for _ in range(20):
        ema.update(target)
    assert ema.module.weight[0, 0].item() == pytest.approx(1.0, abs=1e-4)


def test_model_ema_set_copies_outright():
    ema = ModelEma(_tiny_model(0.0), decay=0.9)
    ema.set(_tiny_model(1.0))
    assert ema.module.weight[0, 0].item() == pytest.approx(1.0)


def test_model_ema_does_not_disturb_the_live_model():
    model = _tiny_model(1.0)
    ema = ModelEma(_tiny_model(0.0), decay=0.9)
    ema.update(model)
    assert model.weight[0, 0].item() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Embedder / get_embedder  (positional encoding)
# ---------------------------------------------------------------------------

def test_get_embedder_output_dimension_matches_the_embedding():
    embed, out_dim = get_embedder(multires=4)
    out = embed(torch.rand(5, 3))
    assert out.shape == (5, out_dim)


def test_get_embedder_includes_the_raw_input_first():
    embed, _ = get_embedder(multires=2)
    x = torch.rand(1, 3)
    assert torch.allclose(embed(x)[:, :3], x)


def test_get_embedder_dimension_grows_with_frequencies():
    _, small = get_embedder(multires=2)
    _, large = get_embedder(multires=6)
    assert large > small


def test_get_embedder_minus_one_is_the_identity():
    embed, out_dim = get_embedder(multires=4, i=-1)
    assert out_dim == 3
    x = torch.rand(2, 3)
    assert torch.equal(embed(x), x)


def test_embedder_uses_sin_and_cos_bands():
    embedder = Embedder(include_input=False, input_dims=1, max_freq_log2=0,
                        num_freqs=1, log_sampling=True,
                        periodic_fns=[torch.sin, torch.cos])
    x = torch.tensor([[0.7]])
    out = embedder.embed(x)
    assert out.shape == (1, 2)
    assert out[0, 0].item() == pytest.approx(float(torch.sin(x)))
    assert out[0, 1].item() == pytest.approx(float(torch.cos(x)))


# ---------------------------------------------------------------------------
# ensure_rng / random_boxes
# ---------------------------------------------------------------------------

def test_ensure_rng_from_seed_is_reproducible():
    assert ensure_rng(42).rand() == ensure_rng(42).rand()


def test_ensure_rng_passes_through_a_random_state():
    state = np.random.RandomState(7)
    assert ensure_rng(state) is state


def test_ensure_rng_none_returns_the_global_state():
    assert ensure_rng(None) is np.random.mtrand._rand


def test_random_boxes_are_well_formed():
    boxes = random_boxes(num=16, scale=100, rng=0)
    assert boxes.shape == (16, 4)
    assert (boxes[:, 2] >= boxes[:, 0]).all(), "x2 must not be left of x1"
    assert (boxes[:, 3] >= boxes[:, 1]).all(), "y2 must not be above y1"


def test_random_boxes_are_reproducible_from_a_seed():
    assert torch.equal(random_boxes(num=8, rng=1), random_boxes(num=8, rng=1))
