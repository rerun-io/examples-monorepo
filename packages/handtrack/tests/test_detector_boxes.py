"""Box labels for the RT-DETR hand detector: keypoint boxes, visibility counts, scaling and the >= min_visible rule."""

import math

import torch


def _coco(points_left: list[tuple[float, float]], points_right: list[tuple[float, float]]) -> tuple[torch.Tensor, torch.Tensor]:
    """A one-image COCO-133 array with the given left / right hand keypoints in slots 91.. / 112.. and confidence 1 there."""
    from handtrack.labels.coco2d import COCO_SLOTS, RIGHT_HAND_SLOT_OFFSET

    uv = torch.full((1, 133, 2), torch.nan)
    confidence = torch.zeros((1, 133))
    slots = list(COCO_SLOTS)
    for offset, points in ((0, points_left), (RIGHT_HAND_SLOT_OFFSET, points_right)):
        for slot, point in zip(slots, points, strict=False):
            uv[0, slot + offset] = torch.tensor(point)
            confidence[0, slot + offset] = 1.0
    return uv, confidence


def test_keypoint_box_is_clipped_extent_and_visible_counts_inside_points() -> None:
    from handtrack.data.detector_boxes import point_boxes
    from handtrack.labels.coco2d import counted_keypoints, hand_keypoints

    left = [(10.0 + i, 20.0 + 2 * i) for i in range(20)]  # all inside a 100x80 image
    right = [(90.0 + 2 * i, 40.0) for i in range(20)]  # x 90..128: five inside (90, 92, 94, 96, 98)
    points, usable = hand_keypoints(*_coco(left, right))
    assert points.shape == (1, 2, 21, 2) and not bool(usable[0, 0, 20])  # palm centre has no COCO point
    boxes = point_boxes(points, usable, 100, 80)
    assert torch.allclose(boxes[0, 0], torch.tensor([10.0, 20.0, 29.0, 58.0]))
    assert torch.allclose(boxes[0, 1], torch.tensor([90.0, 40.0, 100.0, 40.0]))  # clipped at the right edge
    assert counted_keypoints(points, usable, 100, 80).sum(-1).tolist() == [[20, 5]]
    hidden = torch.zeros((1, 2, 21), dtype=torch.bool)
    hidden[0, 0, :3] = True
    assert counted_keypoints(points, usable, 100, 80, hidden).sum(-1).tolist() == [[17, 5]]


def test_point_boxes_nan_without_points_or_wholly_outside() -> None:
    from handtrack.data.detector_boxes import point_boxes

    points = torch.tensor([[[-50.0, 10.0], [-20.0, 30.0]], [[5.0, 5.0], [6.0, 6.0]]])
    usable = torch.tensor([[True, True], [False, False]])
    boxes = point_boxes(points, usable, 100, 80)
    assert torch.isnan(boxes).all()


def test_scale_boxes_about_centre_and_clipped() -> None:
    from handtrack.data.detector_boxes import scale_boxes

    boxes = torch.tensor([[10.0, 10.0, 30.0, 50.0], [90.0, 0.0, 100.0, 10.0], [math.nan] * 4])
    scaled = scale_boxes(boxes, 1.5, 100, 80)
    assert torch.allclose(scaled[0], torch.tensor([5.0, 0.0, 35.0, 60.0]))
    assert torch.allclose(scaled[1], torch.tensor([87.5, 0.0, 100.0, 12.5]))
    assert torch.isnan(scaled[2]).all()


def test_box_targets_apply_min_visible_and_normalise_cxcywh() -> None:
    from handtrack.data.detector_boxes import DetectorLabelConfig, box_targets

    boxes = torch.tensor([[[10.0, 20.0, 30.0, 60.0], [50.0, 50.0, 52.0, 70.0]]])
    visible = torch.tensor([[5, 21]])
    targets, keep = box_targets(boxes, visible, 100, 80, DetectorLabelConfig())
    assert keep.tolist() == [[True, False]]  # the right box is 2 px wide (< min_box_px)
    assert torch.allclose(targets[0, 0], torch.tensor([0.2, 0.5, 0.2, 0.5]))
    assert torch.isnan(targets[0, 1]).all()
    _, strict = box_targets(boxes, torch.tensor([[4, 21]]), 100, 80, DetectorLabelConfig(min_box_px=1.0))
    assert strict.tolist() == [[False, True]]
