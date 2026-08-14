"""Automated tests for the YOLO-conversion helpers in convert_to_yolo_format.py.

These cover the same behaviours the manual scripts in this directory poke at
(test_conversion.py, test_iou_filtering.py, test_multi_detection.py) but do it
directly against the pure functions, so they need no GPU, no model checkpoint
and no sample imagery, and they run in milliseconds.

Tests marked xfail(strict=True) document defects found while vetting these
helpers. They will start failing the moment the underlying bug is fixed, which
is the signal to delete the marker.
"""

import textwrap

import pytest
import torch

from convert_to_yolo_format import (
    calculate_box_area,
    calculate_iou,
    convert_to_yolo_format,
    get_class_mapping,
    remove_duplicate_detections,
)


def corners(box):
    """[cx, cy, w, h] -> [x1, y1, x2, y2]."""
    cx, cy, w, h = box
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


# --------------------------------------------------------------------------
# calculate_iou
# --------------------------------------------------------------------------

def test_iou_of_identical_boxes_is_one():
    assert calculate_iou([0.5, 0.5, 0.4, 0.4], [0.5, 0.5, 0.4, 0.4]) == pytest.approx(1.0)


def test_iou_of_disjoint_boxes_is_zero():
    assert calculate_iou([0.2, 0.2, 0.2, 0.2], [0.8, 0.8, 0.2, 0.2]) == 0.0


def test_iou_of_edge_touching_boxes_is_zero():
    # Share the boundary x=0.5 but have no area in common.
    assert calculate_iou([0.25, 0.5, 0.5, 0.5], [0.75, 0.5, 0.5, 0.5]) == 0.0


def test_iou_of_degenerate_zero_area_boxes_is_zero_not_nan():
    iou = calculate_iou([0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0])
    assert iou == 0.0


def test_iou_is_symmetric():
    a, b = [0.4, 0.4, 0.4, 0.3], [0.5, 0.45, 0.3, 0.4]
    assert calculate_iou(a, b) == pytest.approx(calculate_iou(b, a))


def test_iou_known_value_half_overlap():
    # Two unit-quarter boxes overlapping in exactly half their area.
    a = [0.25, 0.5, 0.5, 0.5]          # x from 0.00 to 0.50
    b = [0.375, 0.5, 0.5, 0.5]         # x from 0.125 to 0.625
    # intersection x from 0.125 to 0.50 => 0.375 * 0.5 = 0.1875
    # union = 0.25 + 0.25 - 0.1875     => 0.3125
    assert calculate_iou(a, b) == pytest.approx(0.1875 / 0.3125)


def test_iou_matches_torchvision_reference():
    torchvision_ops = pytest.importorskip("torchvision.ops")
    import random

    random.seed(1234)
    for _ in range(200):
        def rand_box():
            w = random.uniform(0.01, 0.6)
            h = random.uniform(0.01, 0.6)
            return [random.uniform(w / 2, 1 - w / 2),
                    random.uniform(h / 2, 1 - h / 2), w, h]

        a, b = rand_box(), rand_box()
        ref = float(torchvision_ops.box_iou(
            torch.tensor([corners(a)]), torch.tensor([corners(b)]))[0, 0])
        assert calculate_iou(a, b) == pytest.approx(ref, abs=1e-6)


# --------------------------------------------------------------------------
# calculate_box_area
# --------------------------------------------------------------------------

def test_box_area_uses_width_times_height():
    assert calculate_box_area([0.3, 0.7, 0.25, 0.4]) == pytest.approx(0.1)


def test_box_area_ignores_centre_position():
    assert calculate_box_area([0.1, 0.1, 0.2, 0.2]) == calculate_box_area([0.9, 0.9, 0.2, 0.2])


# --------------------------------------------------------------------------
# remove_duplicate_detections
# --------------------------------------------------------------------------

def test_single_detection_is_returned_untouched():
    boxes = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    phrases = ["screen"]
    conf = torch.tensor([0.9])
    out_b, out_p, out_c = remove_duplicate_detections(boxes, phrases, conf)
    assert torch.equal(out_b, boxes)
    assert out_p == phrases


def test_overlapping_duplicate_is_suppressed():
    boxes = torch.tensor([
        [0.50, 0.50, 0.40, 0.40],      # large
        [0.51, 0.51, 0.38, 0.38],      # near-identical, should be suppressed
    ])
    out_b, out_p, _ = remove_duplicate_detections(
        boxes, ["big", "dup"], torch.tensor([0.7, 0.8]), iou_threshold=0.5)
    assert len(out_b) == 1
    assert out_p == ["big"], "the larger-area box should survive"


def test_disjoint_detections_are_all_kept():
    boxes = torch.tensor([
        [0.20, 0.20, 0.20, 0.20],
        [0.80, 0.80, 0.20, 0.20],
    ])
    out_b, out_p, _ = remove_duplicate_detections(
        boxes, ["a", "b"], torch.tensor([0.5, 0.5]), iou_threshold=0.5)
    assert len(out_b) == 2


def test_threshold_controls_suppression():
    # These two overlap with IoU of roughly 0.47.
    boxes = torch.tensor([
        [0.50, 0.50, 0.40, 0.40],
        [0.62, 0.50, 0.40, 0.40],
    ])
    phrases, conf = ["a", "b"], torch.tensor([0.5, 0.5])
    iou = calculate_iou([0.50, 0.50, 0.40, 0.40], [0.62, 0.50, 0.40, 0.40])

    kept_low, _, _ = remove_duplicate_detections(
        boxes, phrases, conf, iou_threshold=iou - 0.05)
    kept_high, _, _ = remove_duplicate_detections(
        boxes, phrases, conf, iou_threshold=iou + 0.05)

    assert len(kept_low) == 1, "a threshold below the pair's IoU should suppress"
    assert len(kept_high) == 2, "a threshold above the pair's IoU should keep both"


def test_phrases_and_confidences_stay_aligned_with_boxes():
    boxes = torch.tensor([
        [0.20, 0.20, 0.10, 0.10],      # small
        [0.70, 0.70, 0.40, 0.40],      # large
    ])
    out_b, out_p, out_c = remove_duplicate_detections(
        boxes, ["small", "large"], torch.tensor([0.1, 0.9]), iou_threshold=0.5)

    # Whatever the ordering, each surviving box keeps its own phrase/confidence.
    for box, phrase, conf in zip(out_b, out_p, out_c):
        area = float(box[2] * box[3])
        if phrase == "large":
            assert area == pytest.approx(0.16)
            assert float(conf) == pytest.approx(0.9)
        else:
            assert area == pytest.approx(0.01)
            assert float(conf) == pytest.approx(0.1)


def test_output_is_ordered_by_descending_area():
    """Documents that filtering reorders results; it does not preserve input order."""
    boxes = torch.tensor([
        [0.20, 0.20, 0.10, 0.10],      # small, first on input
        [0.70, 0.70, 0.40, 0.40],      # large, second on input
    ])
    _, out_p, _ = remove_duplicate_detections(
        boxes, ["small", "large"], torch.tensor([0.9, 0.1]), iou_threshold=0.5)
    assert out_p == ["large", "small"]


def test_empty_detection_set_is_handled():
    boxes = torch.zeros((0, 4))
    out_b, out_p, out_c = remove_duplicate_detections(boxes, [], torch.zeros(0))
    assert len(out_b) == 0


# --------------------------------------------------------------------------
# get_class_mapping
# --------------------------------------------------------------------------

def test_default_class_mapping_starts_at_zero_and_is_contiguous():
    mapping = get_class_mapping(None)
    assert mapping["screen"] == 0
    assert sorted(mapping.values()) == list(range(len(mapping)))


def test_class_mapping_read_from_file_preserves_order():
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("screen\nmonitor\ndisplay\n")
        path = fh.name
    try:
        assert get_class_mapping(path) == {"screen": 0, "monitor": 1, "display": 2}
    finally:
        os.unlink(path)


def test_missing_class_file_falls_back_to_defaults():
    assert get_class_mapping("/nonexistent/classes.txt") == get_class_mapping(None)


@pytest.mark.xfail(strict=True, reason=(
    "DEFECT: get_class_mapping does not skip blank lines, so a classes.txt with "
    "a trailing or embedded blank line yields an empty-string class and shifts "
    "every later class id."))
def test_blank_lines_in_class_file_are_ignored():
    import tempfile, os
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write("screen\n\nmonitor\n")
        path = fh.name
    try:
        assert get_class_mapping(path) == {"screen": 0, "monitor": 1}
    finally:
        os.unlink(path)


# --------------------------------------------------------------------------
# convert_to_yolo_format
# --------------------------------------------------------------------------

def test_in_bounds_box_passes_through_unchanged():
    out = convert_to_yolo_format([torch.tensor([0.5, 0.5, 0.4, 0.4])], 640, 480)
    assert [float(v) for v in out[0]] == pytest.approx([0.5, 0.5, 0.4, 0.4])


def test_each_box_yields_four_values():
    out = convert_to_yolo_format(
        [torch.tensor([0.5, 0.5, 0.4, 0.4]), torch.tensor([0.2, 0.2, 0.1, 0.1])], 640, 480)
    assert len(out) == 2
    assert all(len(b) == 4 for b in out)


def test_negative_and_oversized_components_are_clamped_into_unit_range():
    out = convert_to_yolo_format([torch.tensor([-0.3, 1.4, 2.0, -0.5])], 640, 480)
    cx, cy, w, h = (float(v) for v in out[0])
    assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0
    assert 0.0 <= w <= 1.0 and 0.0 <= h <= 1.0


@pytest.mark.xfail(strict=True, reason=(
    "DEFECT: clamping is applied to centre and size independently, so a box can "
    "still extend past the image edge. cx=0.95 with w=0.50 gives x2=1.20. YOLO "
    "annotations are expected to lie within the image."))
def test_clamped_box_stays_inside_the_image():
    out = convert_to_yolo_format([torch.tensor([0.95, 0.5, 0.5, 0.2])], 640, 480)
    cx, _, w, _ = (float(v) for v in out[0])
    assert cx + w / 2 <= 1.0 + 1e-6
    assert cx - w / 2 >= -1e-6


@pytest.mark.xfail(strict=True, reason=(
    "DEFECT: image_width and image_height are accepted but never used. "
    "GroundingDINO already emits normalised coordinates, so either the "
    "parameters should be dropped or the function should genuinely denormalise."))
def test_image_dimensions_affect_the_result():
    box = [torch.tensor([0.5, 0.5, 0.4, 0.4])]
    assert convert_to_yolo_format(box, 640, 480) != convert_to_yolo_format(box, 1, 1)
