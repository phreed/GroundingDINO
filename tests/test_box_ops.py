"""Tests for groundingdino/util/box_ops.py.

Pure geometry, no model required. Cross-checked against torchvision where an
equivalent exists. PR #393 modified masks_to_boxes (adding meshgrid
indexing="ij"), so that function is exercised deliberately.
"""

import pytest
import torch

from groundingdino.util.box_ops import (
    box_cxcywh_to_xyxy,
    box_iou,
    box_iou_pairwise,
    box_xyxy_to_cxcywh,
    generalized_box_iou,
    generalized_box_iou_pairwise,
    masks_to_boxes,
)


# ---------------------------------------------------------------------------
# format conversion
# ---------------------------------------------------------------------------

def test_cxcywh_to_xyxy_known_value():
    box = torch.tensor([[10.0, 20.0, 4.0, 6.0]])
    assert box_cxcywh_to_xyxy(box).tolist() == [[8.0, 17.0, 12.0, 23.0]]


def test_xyxy_to_cxcywh_known_value():
    box = torch.tensor([[8.0, 17.0, 12.0, 23.0]])
    assert box_xyxy_to_cxcywh(box).tolist() == [[10.0, 20.0, 4.0, 6.0]]


def test_conversion_round_trips():
    torch.manual_seed(0)
    cxcywh = torch.rand(32, 4) * 100
    cxcywh[:, 2:] += 1.0                      # keep extents positive
    back = box_xyxy_to_cxcywh(box_cxcywh_to_xyxy(cxcywh))
    assert torch.allclose(back, cxcywh, atol=1e-4)


def test_conversion_preserves_leading_dimensions():
    box = torch.rand(2, 5, 4)
    assert box_cxcywh_to_xyxy(box).shape == (2, 5, 4)


# ---------------------------------------------------------------------------
# box_iou  (returns iou AND union, unlike torchvision)
# ---------------------------------------------------------------------------

def test_box_iou_returns_matrix_and_union():
    boxes1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    boxes2 = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    iou, union = box_iou(boxes1, boxes2)
    assert iou.shape == (1, 2)
    assert union.shape == (1, 2)
    assert iou[0, 0] == pytest.approx(1.0, abs=1e-5)
    assert iou[0, 1] == pytest.approx(0.0)
    assert union[0, 0] == pytest.approx(100.0)      # identical boxes
    assert union[0, 1] == pytest.approx(200.0)      # disjoint


def test_box_iou_half_overlap():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[5.0, 0.0, 15.0, 10.0]])
    iou, union = box_iou(a, b)
    # intersection 50, union 150
    assert iou[0, 0] == pytest.approx(50.0 / 150.0, abs=1e-5)
    assert union[0, 0] == pytest.approx(150.0)


def test_box_iou_matches_torchvision():
    tv = pytest.importorskip("torchvision.ops")
    torch.manual_seed(1)
    a = torch.rand(7, 2) * 50
    b = torch.rand(5, 2) * 50
    boxes1 = torch.cat([a, a + torch.rand(7, 2) * 20 + 1], dim=1)
    boxes2 = torch.cat([b, b + torch.rand(5, 2) * 20 + 1], dim=1)
    ours, _ = box_iou(boxes1, boxes2)
    # This implementation adds 1e-6 to the union, so it is not bit-identical.
    assert torch.allclose(ours, tv.box_iou(boxes1, boxes2), atol=1e-5)


def test_box_iou_of_disjoint_boxes_is_zero():
    a = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[5.0, 5.0, 6.0, 6.0]])
    iou, _ = box_iou(a, b)
    assert iou[0, 0] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# generalized_box_iou
# ---------------------------------------------------------------------------

def test_giou_equals_iou_for_identical_boxes():
    box = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert generalized_box_iou(box, box)[0, 0] == pytest.approx(1.0, abs=1e-5)


def test_giou_is_negative_for_distant_boxes():
    """GIoU penalises separation, so it goes below zero where IoU bottoms out."""
    a = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[100.0, 100.0, 101.0, 101.0]])
    assert generalized_box_iou(a, b)[0, 0] < 0


def test_giou_matches_torchvision():
    tv = pytest.importorskip("torchvision.ops")
    torch.manual_seed(2)
    a = torch.rand(6, 2) * 50
    b = torch.rand(4, 2) * 50
    boxes1 = torch.cat([a, a + torch.rand(6, 2) * 20 + 1], dim=1)
    boxes2 = torch.cat([b, b + torch.rand(4, 2) * 20 + 1], dim=1)
    assert torch.allclose(generalized_box_iou(boxes1, boxes2),
                          tv.generalized_box_iou(boxes1, boxes2), atol=1e-4)


def test_giou_rejects_degenerate_boxes():
    """x1 < x0 trips the guard rather than silently returning nonsense."""
    good = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    inverted = torch.tensor([[1.0, 1.0, 0.0, 0.0]])
    with pytest.raises(AssertionError):
        generalized_box_iou(inverted, good)
    with pytest.raises(AssertionError):
        generalized_box_iou(good, inverted)


# ---------------------------------------------------------------------------
# pairwise variants  (elementwise, not the full N x M matrix)
# ---------------------------------------------------------------------------

def test_box_iou_pairwise_is_elementwise():
    boxes1 = torch.tensor([[0.0, 0.0, 10.0, 10.0], [0.0, 0.0, 10.0, 10.0]])
    boxes2 = torch.tensor([[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]])
    iou, union = box_iou_pairwise(boxes1, boxes2)
    assert iou.shape == (2,), "pairwise returns one value per row, not a matrix"
    assert iou[0] == pytest.approx(1.0)
    assert iou[1] == pytest.approx(0.0)
    assert union.tolist() == pytest.approx([100.0, 200.0])


def test_box_iou_pairwise_agrees_with_the_matrix_diagonal():
    torch.manual_seed(3)
    a = torch.rand(5, 2) * 50
    boxes1 = torch.cat([a, a + torch.rand(5, 2) * 20 + 1], dim=1)
    b = torch.rand(5, 2) * 50
    boxes2 = torch.cat([b, b + torch.rand(5, 2) * 20 + 1], dim=1)
    matrix, _ = box_iou(boxes1, boxes2)
    pairwise, _ = box_iou_pairwise(boxes1, boxes2)
    assert torch.allclose(pairwise, matrix.diagonal(), atol=1e-5)


def test_generalized_box_iou_pairwise_matches_the_matrix_diagonal():
    torch.manual_seed(4)
    a = torch.rand(5, 2) * 50
    boxes1 = torch.cat([a, a + torch.rand(5, 2) * 20 + 1], dim=1)
    b = torch.rand(5, 2) * 50
    boxes2 = torch.cat([b, b + torch.rand(5, 2) * 20 + 1], dim=1)
    pairwise = generalized_box_iou_pairwise(boxes1, boxes2)
    matrix = generalized_box_iou(boxes1, boxes2)
    assert torch.allclose(pairwise, matrix.diagonal(), atol=1e-4)


def test_generalized_box_iou_pairwise_requires_matching_shapes():
    boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    boxes2 = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])
    with pytest.raises(AssertionError):
        generalized_box_iou_pairwise(boxes1, boxes2)


# ---------------------------------------------------------------------------
# masks_to_boxes  (touched by PR #393)
# ---------------------------------------------------------------------------

def test_masks_to_boxes_finds_the_extent_of_a_rectangle():
    mask = torch.zeros(1, 10, 10)
    mask[0, 2:5, 3:8] = 1.0          # rows 2..4, cols 3..7
    box = masks_to_boxes(mask)
    assert box.shape == (1, 4)
    # inclusive coordinates: x0, y0, x1, y1
    assert box[0].tolist() == pytest.approx([3.0, 2.0, 7.0, 4.0])


def test_masks_to_boxes_handles_several_masks():
    masks = torch.zeros(2, 8, 8)
    masks[0, 1:3, 1:3] = 1.0
    masks[1, 5:7, 4:8] = 1.0
    boxes = masks_to_boxes(masks)
    assert boxes.shape == (2, 4)
    assert boxes[0].tolist() == pytest.approx([1.0, 1.0, 2.0, 2.0])
    assert boxes[1].tolist() == pytest.approx([4.0, 5.0, 7.0, 6.0])


def test_masks_to_boxes_on_an_empty_tensor():
    assert masks_to_boxes(torch.zeros(0, 4, 4)).shape == (0, 4)


def test_masks_to_boxes_matches_torchvision():
    tv = pytest.importorskip("torchvision.ops")
    torch.manual_seed(5)
    masks = torch.zeros(3, 12, 12)
    masks[0, 1:6, 2:9] = 1
    masks[1, 0:3, 0:3] = 1
    masks[2, 7:12, 5:12] = 1
    assert torch.allclose(masks_to_boxes(masks),
                          tv.masks_to_boxes(masks.bool()).float())


def test_masks_to_boxes_single_pixel():
    mask = torch.zeros(1, 5, 5)
    mask[0, 3, 2] = 1.0
    assert masks_to_boxes(mask)[0].tolist() == pytest.approx([2.0, 3.0, 2.0, 3.0])
