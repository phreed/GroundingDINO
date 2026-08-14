"""Tests for BatchedModel, the batched float16 inference API from PR #279.

The notebook that PR shipped was the only usage example, and it has since been
dropped, so this is the sole coverage of that API.

Most of the surface is static or classmethod and needs no weights. The two
tests marked `slow` build a real model on CPU with an empty checkpoint (the
state dict is loaded with strict=False), which takes a couple of seconds to
construct and about twelve to run a two-image batch.
"""

import os
import tempfile
import warnings

import numpy as np
import pytest
import torch

from groundingdino.util.inference import BatchedModel

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO_ROOT, "groundingdino", "config",
                      "GroundingDINO_SwinT_OGC.py")


# ---------------------------------------------------------------------------
# preprocess_image
# ---------------------------------------------------------------------------

def test_preprocess_resizes_shorter_side_to_800_and_keeps_the_batch():
    batch = torch.rand(3, 3, 100, 200)
    out = BatchedModel.preprocess_image(batch)
    assert out.shape[0] == 3, "batch dimension must survive"
    assert out.shape[1] == 3, "channel dimension must survive"
    assert min(out.shape[-2:]) == 800, "the shorter side is resized to 800"


def test_preprocess_preserves_aspect_ratio():
    batch = torch.rand(1, 3, 100, 200)          # 1:2
    out = BatchedModel.preprocess_image(batch)
    h, w = out.shape[-2:]
    assert w / h == pytest.approx(2.0, rel=1e-2)


def test_preprocess_applies_imagenet_normalisation():
    # A constant image equal to the mean must normalise to ~0.
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    batch = mean.expand(1, 3, 64, 64).clone()
    out = BatchedModel.preprocess_image(batch)
    assert out.abs().max() < 1e-4


def test_preprocess_does_not_mutate_its_input():
    batch = torch.rand(1, 3, 100, 200)
    before = batch.clone()
    BatchedModel.preprocess_image(batch)
    assert torch.equal(batch, before)


# ---------------------------------------------------------------------------
# phrases2classes
# ---------------------------------------------------------------------------

def test_phrases2classes_maps_each_phrase_to_its_class_index():
    assert list(BatchedModel.phrases2classes(["cat", "dog"], ["cat", "dog"])) == [0, 1]


def test_phrases2classes_is_case_insensitive():
    # This is what distinguishes it from Model.phrases2classes, which is not.
    assert list(BatchedModel.phrases2classes(["A Cat sitting"], ["cat"])) == [0]


def test_phrases2classes_matches_substrings():
    assert list(BatchedModel.phrases2classes(["a large dog"], ["dog"])) == [0]


def test_phrases2classes_yields_none_for_unmatched_phrases():
    result = BatchedModel.phrases2classes(["horse"], ["cat", "dog"])
    assert result.tolist() == [None]


def test_phrases2classes_takes_the_first_matching_class():
    # "cat" appears before "cathedral" in the class list, so it wins.
    assert list(BatchedModel.phrases2classes(["cathedral"], ["cat", "cathedral"])) == [0]


def test_phrases2classes_on_empty_input():
    assert len(BatchedModel.phrases2classes([], ["cat"])) == 0


# ---------------------------------------------------------------------------
# post_process_result
# ---------------------------------------------------------------------------

def test_post_process_scales_and_converts_to_xyxy():
    boxes = [torch.tensor([[0.5, 0.5, 0.2, 0.2]])]      # normalised cxcywh
    logits = [torch.tensor([0.9])]
    bbox, conf, class_id = BatchedModel.post_process_result(
        boxes_cxcywh=boxes, logits=logits, nms_threshold=0.5,
        source_size=(480, 640), phrases=[["cat"]], text_prompts=[["cat"]])
    # cx=320 cy=240 w=128 h=96  ->  x1=256 y1=192 x2=384 y2=288
    assert bbox[0][0].tolist() == pytest.approx([256.0, 192.0, 384.0, 288.0])
    assert conf[0].tolist() == pytest.approx([0.9])
    assert class_id[0].tolist() == [0]


def test_post_process_does_not_mutate_the_input_boxes():
    """Regression: this used `bbox_cxcywh *= ...`, scaling the caller's tensor
    in place, so a second call re-scaled already-scaled boxes."""
    boxes = [torch.tensor([[0.5, 0.5, 0.2, 0.2]])]
    before = boxes[0].clone()
    logits = [torch.tensor([0.9])]
    kwargs = dict(nms_threshold=0.5, source_size=(480, 640),
                  phrases=[["cat"]], text_prompts=[["cat"]])
    first, _, _ = BatchedModel.post_process_result(
        boxes_cxcywh=boxes, logits=logits, **kwargs)
    assert torch.equal(boxes[0], before), "input tensor was modified in place"

    second, _, _ = BatchedModel.post_process_result(
        boxes_cxcywh=boxes, logits=logits, **kwargs)
    assert torch.equal(first[0], second[0]), "repeated calls must agree"


def test_post_process_applies_nms_keeping_the_confident_box():
    boxes = [torch.tensor([[0.5, 0.5, 0.4, 0.4],
                           [0.5, 0.5, 0.4, 0.4]])]      # identical, IoU 1.0
    logits = [torch.tensor([0.3, 0.95])]
    bbox, conf, _ = BatchedModel.post_process_result(
        boxes_cxcywh=boxes, logits=logits, nms_threshold=0.5,
        source_size=(100, 100), phrases=[["cat", "cat"]], text_prompts=[["cat"]])
    assert len(bbox[0]) == 1, "one of two fully overlapping boxes must be dropped"
    assert conf[0].tolist() == pytest.approx([0.95]), "the survivor is the confident one"


def test_post_process_keeps_disjoint_boxes():
    boxes = [torch.tensor([[0.2, 0.2, 0.1, 0.1],
                           [0.8, 0.8, 0.1, 0.1]])]
    logits = [torch.tensor([0.9, 0.8])]
    bbox, _, _ = BatchedModel.post_process_result(
        boxes_cxcywh=boxes, logits=logits, nms_threshold=0.5,
        source_size=(100, 100), phrases=[["cat", "dog"]],
        text_prompts=[["cat", "dog"]])
    assert len(bbox[0]) == 2


def test_post_process_returns_one_entry_per_image():
    boxes = [torch.tensor([[0.5, 0.5, 0.2, 0.2]]),
             torch.tensor([[0.3, 0.3, 0.1, 0.1]])]
    logits = [torch.tensor([0.9]), torch.tensor([0.7])]
    bbox, conf, class_id = BatchedModel.post_process_result(
        boxes_cxcywh=boxes, logits=logits, nms_threshold=0.5,
        source_size=(100, 100), phrases=[["cat"], ["dog"]],
        text_prompts=[["cat", "dog"], ["cat", "dog"]])
    assert len(bbox) == len(conf) == len(class_id) == 2
    assert class_id[0].tolist() == [0]      # "cat"
    assert class_id[1].tolist() == [1]      # "dog"


# ---------------------------------------------------------------------------
# Construction and end-to-end prediction
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def empty_checkpoint():
    handle = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    handle.close()
    torch.save({"model": {}}, handle.name)      # loaded with strict=False
    yield handle.name
    os.unlink(handle.name)


@pytest.mark.slow
def test_init_honours_the_device_argument(empty_checkpoint):
    """Regression for an interaction between two merged PRs.

    PR #279 wrote BatchedModel.__init__ without forwarding device= to
    load_model, which was harmless while load_model ignored the argument.
    PR #456 then made load_model apply it, defaulting to "cuda" -- so
    BatchedModel(device="cpu") began failing with "Torch not compiled with CUDA
    enabled" on any host without CUDA. Neither PR is wrong alone.
    """
    pytest.importorskip("transformers")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = BatchedModel(CONFIG, empty_checkpoint, device="cpu")
        except OSError as exc:
            pytest.skip(f"bert-base-uncased unavailable: {exc}")
    assert next(model._model.parameters()).device.type == "cpu"


@pytest.mark.slow
def test_predict_returns_aligned_per_image_results(empty_checkpoint):
    pytest.importorskip("transformers")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = BatchedModel(CONFIG, empty_checkpoint, device="cpu")
        except OSError as exc:
            pytest.skip(f"bert-base-uncased unavailable: {exc}")

        torch.manual_seed(0)
        batch = torch.rand(2, 3, 80, 100)
        # Thresholds are low because the detector head is randomly initialised;
        # this exercises the plumbing, not detection quality.
        bboxes, confs, class_ids = model.predict(
            batch, ["cat", "dog"], box_threshold=0.05, text_threshold=0.05)

    assert len(bboxes) == len(confs) == len(class_ids) == 2, "one result per image"
    for bbox, conf, class_id in zip(bboxes, confs, class_ids):
        assert bbox.ndim == 2 and bbox.shape[1] == 4, "boxes are xyxy"
        assert len(conf) == len(bbox), "one confidence per box"
        assert len(class_id) == len(bbox), "one class id per box"
        # Boxes are in source-image pixel coordinates, not normalised.
        if len(bbox):
            assert bbox.max() > 1.5, "post-processing should scale to pixels"


@pytest.mark.slow
def test_call_is_an_alias_for_predict(empty_checkpoint):
    pytest.importorskip("transformers")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = BatchedModel(CONFIG, empty_checkpoint, device="cpu")
        except OSError as exc:
            pytest.skip(f"bert-base-uncased unavailable: {exc}")

        torch.manual_seed(0)
        batch = torch.rand(1, 3, 64, 64)
        via_predict = model.predict(batch, ["cat"], box_threshold=0.05,
                                    text_threshold=0.05)
        torch.manual_seed(0)
        via_call = model(batch, ["cat"], box_threshold=0.05, text_threshold=0.05)

    assert len(via_predict[0]) == len(via_call[0])
    assert torch.equal(via_predict[0][0], via_call[0][0])
