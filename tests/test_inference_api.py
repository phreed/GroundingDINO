"""Tests for the non-batched inference API in groundingdino/util/inference.py.

Covers preprocess_caption, load_image/transform_image, annotate, the Model
class ("NEW API") and the module-level predict(). predict() matters
particularly: it was rewritten during the PR #380 conflict resolution to go in
through forward_nn with a pre-computed BERT hidden state.

BatchedModel lives in test_batched_model.py.
"""

import os
import tempfile
import warnings

import numpy as np
import pytest
import torch
from PIL import Image

from groundingdino.util.inference import (
    Model,
    annotate,
    load_image,
    preprocess_caption,
    transform_image,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(REPO_ROOT, "groundingdino", "config",
                      "GroundingDINO_SwinT_OGC.py")


@pytest.fixture(scope="module")
def sample_image_path():
    """A small RGB image on disk."""
    array = (np.random.RandomState(0).rand(60, 80, 3) * 255).astype(np.uint8)
    handle = tempfile.NamedTemporaryFile(suffix=".png", delete=False)
    handle.close()
    Image.fromarray(array).save(handle.name)
    yield handle.name
    os.unlink(handle.name)


@pytest.fixture(scope="module")
def empty_checkpoint():
    handle = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    handle.close()
    torch.save({"model": {}}, handle.name)      # loaded with strict=False
    yield handle.name
    os.unlink(handle.name)


# ---------------------------------------------------------------------------
# preprocess_caption
# ---------------------------------------------------------------------------

def test_preprocess_caption_lowercases_and_terminates():
    assert preprocess_caption("A Cat") == "a cat."


def test_preprocess_caption_leaves_an_existing_full_stop():
    assert preprocess_caption("a cat.") == "a cat."


def test_preprocess_caption_strips_surrounding_whitespace():
    assert preprocess_caption("  a cat  ") == "a cat."


def test_preprocess_caption_on_an_empty_string():
    assert preprocess_caption("") == "."


# ---------------------------------------------------------------------------
# load_image / transform_image
# ---------------------------------------------------------------------------

def test_load_image_returns_source_array_and_transformed_tensor(sample_image_path):
    source, tensor = load_image(sample_image_path)
    assert isinstance(source, np.ndarray)
    assert source.shape == (60, 80, 3), "the source array keeps the original size"
    assert isinstance(tensor, torch.Tensor)
    assert tensor.shape[0] == 3, "the tensor is CHW"


def test_load_image_resizes_the_shorter_side_to_800(sample_image_path):
    _, tensor = load_image(sample_image_path)
    assert min(tensor.shape[-2:]) == 800


def test_transform_image_matches_load_image(sample_image_path):
    pil = Image.open(sample_image_path).convert("RGB")
    source, tensor = transform_image(pil)
    file_source, file_tensor = load_image(sample_image_path)
    assert np.array_equal(source, file_source)
    assert torch.allclose(tensor, file_tensor)


def test_transform_image_normalisation_moves_values_off_the_unit_range(sample_image_path):
    pil = Image.open(sample_image_path).convert("RGB")
    _, tensor = transform_image(pil)
    assert tensor.min() < 0.0, "ImageNet normalisation produces negative values"


# ---------------------------------------------------------------------------
# Model static helpers
# ---------------------------------------------------------------------------

def test_model_preprocess_image_converts_bgr_and_resizes():
    bgr = (np.random.RandomState(1).rand(60, 80, 3) * 255).astype(np.uint8)
    tensor = Model.preprocess_image(bgr)
    assert tensor.shape[0] == 3, "output is CHW"
    assert min(tensor.shape[-2:]) == 800


def test_model_preprocess_image_respects_the_max_size_cap():
    """RandomResize([800], max_size=1333) caps the long edge, so a very
    elongated image ends up with a shorter side below 800."""
    bgr = (np.random.RandomState(1).rand(50, 90, 3) * 255).astype(np.uint8)
    tensor = Model.preprocess_image(bgr)
    assert max(tensor.shape[-2:]) <= 1333, "the long edge is capped"
    assert min(tensor.shape[-2:]) < 800, "so the short edge falls short of 800"


def test_model_and_batched_model_preprocessing_differ_on_long_images():
    """Model.preprocess_image caps the long edge at 1333;
    BatchedModel.preprocess_image does not. Same name, different behaviour."""
    from groundingdino.util.inference import BatchedModel

    bgr = (np.random.RandomState(9).rand(50, 200, 3) * 255).astype(np.uint8)
    single = Model.preprocess_image(bgr)
    batched = BatchedModel.preprocess_image(
        torch.from_numpy(bgr).permute(2, 0, 1).float().unsqueeze(0) / 255.0)

    assert max(single.shape[-2:]) <= 1333, "the single-image path is capped"
    assert min(single.shape[-2:]) < 800, "and so misses the 800 target"
    assert min(batched.shape[-2:]) == 800, "the batched path hits 800 exactly"
    assert max(batched.shape[-2:]) > 1333, "because it applies no cap"


def test_model_post_process_result_scales_to_pixels():
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    logits = torch.tensor([0.9])
    detections = Model.post_process_result(source_h=480, source_w=640,
                                           boxes=boxes, logits=logits)
    # cx=320 cy=240 w=128 h=96 -> x1=256 y1=192 x2=384 y2=288
    assert detections.xyxy[0] == pytest.approx([256.0, 192.0, 384.0, 288.0])
    assert detections.confidence[0] == pytest.approx(0.9)


def test_model_post_process_result_handles_no_detections():
    detections = Model.post_process_result(source_h=10, source_w=10,
                                           boxes=torch.zeros(0, 4),
                                           logits=torch.zeros(0))
    assert len(detections.xyxy) == 0


def test_model_phrases2classes_maps_to_indices():
    assert list(Model.phrases2classes(["cat", "dog"], ["cat", "dog"])) == [0, 1]


def test_model_phrases2classes_is_case_sensitive():
    """Deliberately different from BatchedModel.phrases2classes, which lowercases
    both sides. Same method name, two classes, different semantics."""
    assert Model.phrases2classes(["A Cat"], ["cat"]).tolist() == [None]
    assert list(Model.phrases2classes(["a cat"], ["cat"])) == [0]


def test_model_phrases2classes_yields_none_for_unmatched():
    assert Model.phrases2classes(["horse"], ["cat"]).tolist() == [None]


# ---------------------------------------------------------------------------
# annotate
# ---------------------------------------------------------------------------

def test_annotate_returns_an_image_of_the_same_size():
    source = (np.random.RandomState(2).rand(40, 60, 3) * 255).astype(np.uint8)
    boxes = torch.tensor([[0.5, 0.5, 0.4, 0.4]])
    logits = torch.tensor([0.87])
    out = annotate(source, boxes, logits, ["cat"])
    assert out.shape == source.shape
    assert out.dtype == source.dtype


def test_annotate_does_not_mutate_the_source_image():
    source = (np.random.RandomState(3).rand(40, 60, 3) * 255).astype(np.uint8)
    before = source.copy()
    annotate(source, torch.tensor([[0.5, 0.5, 0.4, 0.4]]), torch.tensor([0.9]), ["cat"])
    assert np.array_equal(source, before)


def test_annotate_with_no_detections():
    source = (np.random.RandomState(4).rand(20, 20, 3) * 255).astype(np.uint8)
    out = annotate(source, torch.zeros(0, 4), torch.zeros(0), [])
    assert out.shape == source.shape


def test_annotate_draws_something():
    """A blank canvas must come back changed once a box is drawn on it."""
    source = np.zeros((40, 60, 3), dtype=np.uint8)
    out = annotate(source, torch.tensor([[0.5, 0.5, 0.5, 0.5]]),
                   torch.tensor([0.9]), ["cat"])
    assert out.any(), "expected annotation pixels to be written"


# ---------------------------------------------------------------------------
# Model end to end
# ---------------------------------------------------------------------------

def _build_model(empty_checkpoint):
    pytest.importorskip("transformers")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return Model(CONFIG, empty_checkpoint, device="cpu")
        except OSError as exc:
            pytest.skip(f"bert-base-uncased unavailable: {exc}")


@pytest.mark.slow
def test_model_constructs_on_cpu(empty_checkpoint):
    model = _build_model(empty_checkpoint)
    assert model.device == "cpu"
    assert next(model.model.parameters()).device.type == "cpu"


@pytest.mark.slow
def test_model_predict_with_caption(empty_checkpoint):
    model = _build_model(empty_checkpoint)
    image = (np.random.RandomState(5).rand(60, 80, 3) * 255).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detections, labels = model.predict_with_caption(
            image=image, caption="cat . dog", box_threshold=0.05, text_threshold=0.05)
    assert len(detections.xyxy) == len(labels), "one label per detection"
    if len(detections.xyxy):
        assert detections.xyxy.max() > 1.5, "boxes are in pixel coordinates"


@pytest.mark.slow
def test_model_predict_with_classes_assigns_class_ids(empty_checkpoint):
    model = _build_model(empty_checkpoint)
    image = (np.random.RandomState(6).rand(60, 80, 3) * 255).astype(np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        detections = model.predict_with_classes(
            image=image, classes=["cat", "dog"],
            box_threshold=0.05, text_threshold=0.05)
    assert detections.class_id is not None
    assert len(detections.class_id) == len(detections.xyxy)
    for class_id in detections.class_id:
        assert class_id is None or class_id in (0, 1)


@pytest.mark.slow
def test_module_level_predict_agrees_with_the_caption_api(empty_checkpoint):
    """predict() was rewritten during the PR #380 resolution to call forward_nn
    with a pre-computed BERT hidden state. It must still agree with the
    one-shot caption path through forward()."""
    from groundingdino.util.inference import predict

    model = _build_model(empty_checkpoint)
    image = (np.random.RandomState(7).rand(60, 80, 3) * 255).astype(np.uint8)
    tensor = Model.preprocess_image(image)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boxes, logits, phrases = predict(
            model=model.model, image=tensor, caption="cat . dog",
            box_threshold=0.05, text_threshold=0.05, device="cpu")

        with torch.no_grad():
            direct = model.model(tensor.unsqueeze(0), captions=["cat . dog."])

    assert len(boxes) == len(logits) == len(phrases)
    # predict() filters by box_threshold; the raw call does not, so compare the
    # surviving count against the same mask applied to the direct output.
    expected = (direct["pred_logits"].sigmoid()[0].max(dim=1)[0] > 0.05).sum().item()
    assert len(boxes) == expected


@pytest.mark.slow
def test_predict_remove_combined_path(empty_checkpoint):
    """The remove_combined branch walks separator tokens and uses the
    left/right index arguments of get_phrases_from_posmap."""
    from groundingdino.util.inference import predict

    model = _build_model(empty_checkpoint)
    image = (np.random.RandomState(8).rand(60, 80, 3) * 255).astype(np.uint8)
    tensor = Model.preprocess_image(image)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boxes, logits, phrases = predict(
            model=model.model, image=tensor, caption="cat . dog",
            box_threshold=0.05, text_threshold=0.05, device="cpu",
            remove_combined=True)
    assert len(boxes) == len(logits) == len(phrases)
