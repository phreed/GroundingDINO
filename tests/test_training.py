"""Tests for training/ (PR #376): single-class training and COCO-format loading.

This module had no coverage at all -- 218 statements never executed. Covered
here: the box maths in train.py, its argument parser, GroundingDINODataset and
collate_fn. train_one_epoch/val/main are not covered; they need a real
checkpoint and a full optimisation loop.

train.py does `from datasets import ...`, a flat import that only resolves when
training/ is on sys.path, so the directory is added below.
"""

import json
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAINING_DIR = os.path.join(REPO_ROOT, "training")
if TRAINING_DIR not in sys.path:
    sys.path.insert(0, TRAINING_DIR)

from datasets import GroundingDINODataset, collate_fn      # noqa: E402
from train import box_giou, box_iou, get_args_parser, xywh2xyxy  # noqa: E402


# ---------------------------------------------------------------------------
# xywh2xyxy
# ---------------------------------------------------------------------------

def test_xywh2xyxy_known_value():
    box = torch.tensor([10.0, 20.0, 4.0, 6.0])
    assert xywh2xyxy(box).tolist() == [8.0, 17.0, 12.0, 23.0]


def test_xywh2xyxy_preserves_leading_dimensions():
    assert xywh2xyxy(torch.rand(3, 5, 4)).shape == (3, 5, 4)


def test_xywh2xyxy_agrees_with_the_library_implementation():
    """train.py reimplements what groundingdino.util.box_ops already provides."""
    from groundingdino.util.box_ops import box_cxcywh_to_xyxy

    torch.manual_seed(0)
    boxes = torch.rand(16, 4)
    assert torch.allclose(xywh2xyxy(boxes), box_cxcywh_to_xyxy(boxes), atol=1e-6)


# ---------------------------------------------------------------------------
# box_iou / box_giou  (these take a single box each, not a batch)
# ---------------------------------------------------------------------------

def test_box_iou_of_identical_boxes_is_one():
    box = torch.tensor([0.5, 0.5, 0.2, 0.2])
    assert box_iou(box, box).item() == pytest.approx(1.0)


def test_box_iou_of_disjoint_boxes_is_zero():
    a = torch.tensor([0.1, 0.1, 0.1, 0.1])
    b = torch.tensor([0.9, 0.9, 0.1, 0.1])
    assert box_iou(a, b).item() == pytest.approx(0.0)


def test_box_iou_half_overlap():
    # Two 10x10 boxes offset by 5 along x: intersection 50, union 150.
    a = torch.tensor([5.0, 5.0, 10.0, 10.0])
    b = torch.tensor([10.0, 5.0, 10.0, 10.0])
    assert box_iou(a, b).item() == pytest.approx(50.0 / 150.0, abs=1e-5)


def test_box_iou_matches_torchvision():
    tv = pytest.importorskip("torchvision.ops")
    a = torch.tensor([0.4, 0.4, 0.4, 0.4])
    b = torch.tensor([0.5, 0.5, 0.4, 0.4])
    reference = tv.box_iou(xywh2xyxy(a.unsqueeze(0)), xywh2xyxy(b.unsqueeze(0)))[0, 0]
    assert box_iou(a, b).item() == pytest.approx(float(reference), abs=1e-5)


def test_box_giou_equals_iou_for_identical_boxes():
    box = torch.tensor([0.5, 0.5, 0.2, 0.2])
    assert box_giou(box, box).item() == pytest.approx(1.0, abs=1e-5)


def test_box_giou_is_negative_for_distant_boxes():
    a = torch.tensor([0.05, 0.05, 0.05, 0.05])
    b = torch.tensor([0.95, 0.95, 0.05, 0.05])
    assert box_giou(a, b).item() < 0


def test_box_giou_never_exceeds_iou():
    torch.manual_seed(1)
    for _ in range(20):
        a = torch.rand(4).abs() + 0.05
        b = torch.rand(4).abs() + 0.05
        assert box_giou(a, b).item() <= box_iou(a, b).item() + 1e-6


def test_box_giou_matches_the_library_implementation():
    from groundingdino.util.box_ops import generalized_box_iou

    a = torch.tensor([0.4, 0.4, 0.4, 0.4])
    b = torch.tensor([0.5, 0.5, 0.4, 0.4])
    reference = generalized_box_iou(xywh2xyxy(a.unsqueeze(0)),
                                    xywh2xyxy(b.unsqueeze(0)))[0, 0]
    assert box_giou(a, b).item() == pytest.approx(float(reference), abs=1e-4)


# ---------------------------------------------------------------------------
# get_args_parser
# ---------------------------------------------------------------------------

def test_args_parser_defaults():
    args = get_args_parser().parse_args(
        ["-c", "cfg.py", "-p", "ckpt.pth", "--train_data_path", "data"])
    assert args.batch_size == 2
    assert args.epochs == 50
    assert args.lr == pytest.approx(2e-5)
    assert args.device == "cuda"
    assert args.output_dir == "outputs"


def test_args_parser_requires_config_checkpoint_and_data():
    with pytest.raises(SystemExit):
        get_args_parser().parse_args([])


def test_args_parser_accepts_overrides():
    args = get_args_parser().parse_args(
        ["-c", "cfg.py", "-p", "ckpt.pth", "--train_data_path", "data",
         "--batch_size", "8", "--epochs", "3", "--device", "cpu"])
    assert (args.batch_size, args.epochs, args.device) == (8, 3, "cpu")


# ---------------------------------------------------------------------------
# GroundingDINODataset
# ---------------------------------------------------------------------------

@pytest.fixture
def coco_dataset(tmp_path):
    """A minimal COCO-style directory: two images, one annotation each."""
    image_dir = tmp_path / "image"
    image_dir.mkdir()
    images, annotations = [], []
    for index in range(2):
        name = f"img{index}.png"
        width, height = 40 + index * 10, 30 + index * 10
        array = (np.random.RandomState(index).rand(height, width, 3) * 255).astype(np.uint8)
        Image.fromarray(array).save(image_dir / name)
        images.append({"id": index, "file_name": name, "width": width, "height": height})
        annotations.append({
            "id": index,
            "image_id": index,
            "category_id": 1,
            # x_min, y_min, w, h
            "bbox": [10.0, 5.0, 20.0, 10.0],
        })
    for split in ("train", "val"):
        with open(tmp_path / f"annotations_{split}.json", "w") as handle:
            json.dump({"images": images, "annotations": annotations}, handle)
    return str(tmp_path)


def test_dataset_length_follows_the_image_count(coco_dataset):
    assert len(GroundingDINODataset(coco_dataset, tv=True)) == 2


def test_dataset_reads_the_val_split(coco_dataset):
    assert len(GroundingDINODataset(coco_dataset, tv=False)) == 2


def test_dataset_missing_split_file_raises(tmp_path):
    (tmp_path / "image").mkdir()
    with pytest.raises(FileNotFoundError):
        GroundingDINODataset(str(tmp_path), tv=True)


def test_dataset_item_returns_image_and_target(coco_dataset):
    image, target = GroundingDINODataset(coco_dataset)[0]
    assert isinstance(image, Image.Image)
    assert set(target) >= {"boxes", "labels", "image_id", "caption",
                           "orig_size", "size", "orig_bbox"}


def test_dataset_normalises_the_box_to_cxcywh(coco_dataset):
    _, target = GroundingDINODataset(coco_dataset)[0]
    # image 0 is 40x30; bbox is x=10 y=5 w=20 h=10
    cx, cy, w, h = target["boxes"][0].tolist()
    assert cx == pytest.approx((10 + 20 / 2) / 40)
    assert cy == pytest.approx((5 + 10 / 2) / 30)
    assert w == pytest.approx(20 / 40)
    assert h == pytest.approx(10 / 30)


def test_dataset_normalised_box_lies_in_the_unit_square(coco_dataset):
    for index in range(len(GroundingDINODataset(coco_dataset))):
        _, target = GroundingDINODataset(coco_dataset)[index]
        assert (target["boxes"] >= 0).all() and (target["boxes"] <= 1).all()


def test_dataset_keeps_the_original_bbox_for_verification(coco_dataset):
    _, target = GroundingDINODataset(coco_dataset)[0]
    assert target["orig_bbox"].tolist() == pytest.approx([10.0, 5.0, 20.0, 10.0])


def test_dataset_orig_size_is_height_then_width(coco_dataset):
    _, target = GroundingDINODataset(coco_dataset)[0]
    assert target["orig_size"].tolist() == [30, 40]


def test_dataset_caption_is_the_hardcoded_single_class(coco_dataset):
    """PR #376 is a single-class trainer; the caption is fixed to "polyp.".

    Anyone training on other data has to change this.
    """
    _, target = GroundingDINODataset(coco_dataset)[0]
    assert target["caption"] == "polyp."


def test_dataset_pairs_items_by_position_not_by_image_id(coco_dataset):
    """Both maps are rebuilt with their own counters, so entry i pairs the i-th
    image with the i-th annotation regardless of the image_id recorded in the
    file. That is only correct while there is exactly one annotation per image,
    in the same order."""
    dataset = GroundingDINODataset(coco_dataset)
    assert set(dataset.image_info) == {0, 1}
    assert set(dataset.image_annotations) == {0, 1}
    _, target = dataset[1]
    assert target["image_id"].item() == 1


# ---------------------------------------------------------------------------
# collate_fn
# ---------------------------------------------------------------------------

def test_collate_builds_a_nested_tensor_and_keeps_targets(coco_dataset):
    from groundingdino.util.misc import NestedTensor

    dataset = GroundingDINODataset(coco_dataset)
    batch = [dataset[0], dataset[1]]
    images, targets = collate_fn(batch)
    assert isinstance(images, NestedTensor)
    assert images.tensors.shape[0] == 2
    assert len(targets) == 2


def test_collate_pads_to_the_largest_image_in_the_batch(coco_dataset):
    dataset = GroundingDINODataset(coco_dataset)
    images, _ = collate_fn([dataset[0], dataset[1]])
    # image 0 is 30x40, image 1 is 40x50 -> padded canvas is 40x50
    assert tuple(images.tensors.shape[-2:]) == (40, 50)


def test_collate_mask_marks_the_padded_region(coco_dataset):
    dataset = GroundingDINODataset(coco_dataset)
    images, _ = collate_fn([dataset[0], dataset[1]])
    # The smaller image must have padding flagged; the largest must not.
    assert images.mask[0].any(), "the smaller image should be partly padding"
    assert not images.mask[1].any(), "the largest image needs no padding"


def test_collate_overwrites_orig_size_from_the_pil_image(coco_dataset):
    dataset = GroundingDINODataset(coco_dataset)
    _, targets = collate_fn([dataset[0]])
    assert targets[0]["orig_size"].tolist() == [30, 40]


def test_collate_single_item_batch(coco_dataset):
    dataset = GroundingDINODataset(coco_dataset)
    images, targets = collate_fn([dataset[0]])
    assert images.tensors.shape[0] == 1
    assert len(targets) == 1
