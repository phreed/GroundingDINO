"""Tests for groundingdino/util/slconfig.py and the testable parts of misc.py.

SLConfig is load-bearing: every model config in groundingdino/config/ goes
through it, and load_model's config_overrides argument sets attributes on it.

misc.py is largely distributed-training machinery that needs a process group;
covered here are the pieces that stand alone -- NestedTensor, batching,
SmoothedValue, accuracy, interpolate and the small numeric helpers.
"""

import os

import pytest
import torch

from groundingdino.util.misc import (
    NestedTensor,
    SmoothedValue,
    _max_by_axis,
    accuracy,
    accuracy_onehot,
    clean_state_dict,
    get_rank,
    get_world_size,
    interpolate,
    inverse_sigmoid,
    is_dist_avail_and_initialized,
    is_main_process,
    nested_tensor_from_tensor_list,
)
from groundingdino.util.slconfig import ConfigDict, SLConfig

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO_ROOT, "groundingdino", "config")


# ---------------------------------------------------------------------------
# SLConfig against the real shipped configs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", [
    "GroundingDINO_SwinT_OGC.py",
    "GroundingDINO_SwinB_cfg.py",
    "GroundingDINO_SwinT_OGC_export.py",
])
def test_shipped_configs_load(name):
    cfg = SLConfig.fromfile(os.path.join(CONFIG_DIR, name))
    assert cfg.modelname == "groundingdino"
    assert isinstance(cfg.max_text_len, int)


def test_swinb_config_carries_the_training_keys_from_pr461():
    cfg = SLConfig.fromfile(os.path.join(CONFIG_DIR, "GroundingDINO_SwinB_cfg.py"))
    for key in ("lr", "epochs", "weight_decay", "batch_size", "set_cost_bbox"):
        assert hasattr(cfg, key), f"PR #461 should have added {key}"


def test_checkpointing_defaults_are_on():
    """PR #380 switched these off globally; that was reverted during the merge
    because it regresses training memory for PRs #376 and #461."""
    for name in ("GroundingDINO_SwinT_OGC.py", "GroundingDINO_SwinB_cfg.py"):
        cfg = SLConfig.fromfile(os.path.join(CONFIG_DIR, name))
        assert cfg.use_checkpoint is True
        assert cfg.use_transformer_ckpt is True


# ---------------------------------------------------------------------------
# SLConfig behaviour
# ---------------------------------------------------------------------------

def _write_config(tmp_path, body, name="cfg.py"):
    path = tmp_path / name
    path.write_text(body)
    return str(path)


def test_slconfig_reads_attributes_and_items(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "lr = 0.1\nname = 'dino'\n"))
    assert cfg.lr == 0.1
    assert cfg["name"] == "dino"


def test_slconfig_supports_assignment(tmp_path):
    """load_model's config_overrides relies on setattr working."""
    cfg = SLConfig.fromfile(_write_config(tmp_path, "use_checkpoint = True\n"))
    cfg.use_checkpoint = False
    assert cfg.use_checkpoint is False
    setattr(cfg, "device", "cpu")
    assert cfg.device == "cpu"


def test_slconfig_exposes_filename_and_text(tmp_path):
    path = _write_config(tmp_path, "lr = 0.1\n")
    cfg = SLConfig.fromfile(path)
    assert cfg.filename == path
    assert "lr" in cfg.text


def test_slconfig_len_and_iteration(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "a = 1\nb = 2\n"))
    assert len(cfg) == 2
    assert set(iter(cfg)) == {"a", "b"}


def test_slconfig_nested_dicts_become_attribute_accessible(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "opt = dict(lr=0.5, kind='adam')\n"))
    assert cfg.opt.lr == 0.5
    assert cfg.opt.kind == "adam"


def test_slconfig_missing_key_raises_attribute_error(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "a = 1\n"))
    with pytest.raises(AttributeError):
        cfg.definitely_not_here


def test_slconfig_missing_file_raises(tmp_path):
    with pytest.raises((FileNotFoundError, IOError)):
        SLConfig.fromfile(str(tmp_path / "nope.py"))


def test_slconfig_rejects_a_syntax_error(tmp_path):
    with pytest.raises(SyntaxError):
        SLConfig.fromfile(_write_config(tmp_path, "lr = = 1\n"))


def test_slconfig_merge_from_dict_overrides(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "lr = 0.1\nopt = dict(kind='sgd')\n"))
    cfg.merge_from_dict({"lr": 0.9})
    assert cfg.lr == 0.9


def test_slconfig_copy_is_independent(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "lr = 0.1\n"))
    duplicate = cfg.deepcopy()
    duplicate.lr = 0.9
    assert cfg.lr == 0.1


def test_slconfig_dump_round_trips(tmp_path):
    cfg = SLConfig.fromfile(_write_config(tmp_path, "lr = 0.1\nname = 'dino'\n"))
    out = tmp_path / "dumped.py"
    cfg.dump(str(out))
    reloaded = SLConfig.fromfile(str(out))
    assert reloaded.lr == 0.1
    assert reloaded.name == "dino"


def test_configdict_missing_key_message():
    cfg = ConfigDict({"a": 1})
    with pytest.raises(AttributeError):
        cfg.missing


# ---------------------------------------------------------------------------
# NestedTensor and batching
# ---------------------------------------------------------------------------

def test_max_by_axis_takes_the_elementwise_maximum():
    assert _max_by_axis([[3, 1, 9], [1, 7, 2]]) == [3, 7, 9]


def test_nested_tensor_from_list_pads_to_the_largest():
    tensors = [torch.rand(3, 20, 30), torch.rand(3, 25, 15)]
    nested = nested_tensor_from_tensor_list(tensors)
    assert nested.tensors.shape == (2, 3, 25, 30)
    assert nested.mask.shape == (2, 25, 30)


def test_nested_tensor_mask_is_true_where_padded():
    tensors = [torch.ones(3, 10, 10), torch.ones(3, 20, 20)]
    nested = nested_tensor_from_tensor_list(tensors)
    # First image occupies the top-left 10x10; everything else is padding.
    assert nested.mask[0, 0, 0].item() is False
    assert nested.mask[0, 15, 15].item() is True
    assert not nested.mask[1].any(), "the largest image is not padded"


def test_nested_tensor_preserves_content():
    a = torch.full((3, 4, 5), 0.25)
    nested = nested_tensor_from_tensor_list([a, torch.zeros(3, 6, 7)])
    assert torch.allclose(nested.tensors[0, :, :4, :5], a)


def test_nested_tensor_equal_sizes_need_no_padding():
    nested = nested_tensor_from_tensor_list([torch.rand(3, 8, 8), torch.rand(3, 8, 8)])
    assert nested.tensors.shape == (2, 3, 8, 8)
    assert not nested.mask.any()


def test_nested_tensor_decompose_returns_both_parts():
    nested = nested_tensor_from_tensor_list([torch.rand(3, 4, 4)])
    tensors, mask = nested.decompose()
    assert tensors.shape == (1, 3, 4, 4)
    assert mask.shape == (1, 4, 4)


def test_nested_tensor_to_cpu_is_a_noop_that_returns_a_nested_tensor():
    nested = nested_tensor_from_tensor_list([torch.rand(3, 4, 4)])
    moved = nested.to("cpu")
    assert isinstance(moved, NestedTensor)
    assert moved.tensors.device.type == "cpu"


def test_nested_tensor_repr_mentions_the_tensors():
    nested = nested_tensor_from_tensor_list([torch.rand(3, 4, 4)])
    assert repr(nested)


# ---------------------------------------------------------------------------
# SmoothedValue
# ---------------------------------------------------------------------------

def test_smoothed_value_tracks_running_statistics():
    value = SmoothedValue(window_size=10)
    for number in [1.0, 2.0, 3.0, 4.0]:
        value.update(number)
    assert value.count == 4
    assert value.total == pytest.approx(10.0)
    assert value.global_avg == pytest.approx(2.5)
    assert value.max == pytest.approx(4.0)
    assert value.value == pytest.approx(4.0)


def test_smoothed_value_window_bounds_the_median():
    value = SmoothedValue(window_size=2)
    for number in [100.0, 1.0, 1.0]:
        value.update(number)
    # Only the last two entries are in the window.
    assert value.median == pytest.approx(1.0)
    assert value.global_avg == pytest.approx(34.0)


def test_smoothed_value_update_can_count_more_than_one():
    value = SmoothedValue()
    value.update(5.0, n=4)
    assert value.count == 4
    assert value.total == pytest.approx(20.0)


def test_smoothed_value_formats_without_error():
    value = SmoothedValue(fmt="{median:.2f}")
    value.update(1.5)
    assert "1.50" in str(value)


# ---------------------------------------------------------------------------
# accuracy / interpolate / numeric helpers
# ---------------------------------------------------------------------------

def test_accuracy_top1_is_perfect_for_correct_predictions():
    output = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    target = torch.tensor([1, 0])
    assert accuracy(output, target, topk=(1,))[0].item() == pytest.approx(100.0)


def test_accuracy_top1_is_zero_for_wrong_predictions():
    output = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    target = torch.tensor([0, 1])
    assert accuracy(output, target, topk=(1,))[0].item() == pytest.approx(0.0)


def test_accuracy_topk_is_at_least_top1():
    torch.manual_seed(0)
    output = torch.rand(16, 5)
    target = torch.randint(0, 5, (16,))
    top1, top3 = accuracy(output, target, topk=(1, 3))
    assert top3.item() >= top1.item()


def test_accuracy_on_an_empty_batch():
    assert accuracy(torch.zeros(0, 3), torch.zeros(0, dtype=torch.long))[0].item() == 0.0


def test_accuracy_onehot_requires_near_exact_agreement():
    """Not an argmax metric: it counts rows where |pred - gt| sums below 1e-4."""
    gt = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    assert accuracy_onehot(gt.clone(), gt) == pytest.approx(100.0)
    # Confident but not exact predictions score zero.
    soft = torch.tensor([[0.1, 0.9], [0.9, 0.1]])
    assert accuracy_onehot(soft, gt) == pytest.approx(0.0)


def test_accuracy_onehot_partial_agreement():
    gt = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    pred = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    assert accuracy_onehot(pred, gt) == pytest.approx(50.0)


def test_interpolate_resizes_a_feature_map():
    out = interpolate(torch.rand(1, 3, 8, 8), size=(16, 16))
    assert out.shape == (1, 3, 16, 16)


def test_interpolate_accepts_a_scale_factor():
    out = interpolate(torch.rand(1, 3, 8, 8), scale_factor=2.0)
    assert out.shape[-2:] == (16, 16)


def test_interpolate_on_an_empty_batch_keeps_the_target_size():
    out = interpolate(torch.zeros(0, 3, 8, 8), size=(4, 4))
    assert out.shape == (0, 3, 4, 4)


def test_misc_inverse_sigmoid_inverts_sigmoid():
    x = torch.tensor([-2.0, 0.0, 2.0])
    assert torch.allclose(inverse_sigmoid(x.sigmoid()), x, atol=1e-2)


def test_misc_clean_state_dict_strips_the_module_prefix():
    from collections import OrderedDict
    cleaned = clean_state_dict(OrderedDict([("module.w", torch.zeros(1))]))
    assert list(cleaned) == ["w"]


# ---------------------------------------------------------------------------
# distributed helpers outside a process group
# ---------------------------------------------------------------------------

def test_distributed_helpers_report_single_process_defaults():
    assert is_dist_avail_and_initialized() is False
    assert get_world_size() == 1
    assert get_rank() == 0
    assert is_main_process() is True
