"""Box labels for the RT-DETR hand detector: keypoint boxes, visibility counts, scaling and the >= min_visible rule."""

import math

import torch

LEFT_HAND_COCO: list[int] = [91, *range(93, 112)]
"""COCO-WholeBody left-hand keypoints (wrist 91, thumb 93-95 ... pinky 108-111; 92 is not a hand point), written out so the test does not
reuse the code's slot map; the right hand is the same + 21 (112, 114-132)."""


def _coco(points_left: list[tuple[float, float]], points_right: list[tuple[float, float]]) -> tuple[torch.Tensor, torch.Tensor]:
    """A one-image COCO-133 array with the given left / right hand keypoints and confidence 1 there."""
    uv = torch.full((1, 133, 2), torch.nan)
    confidence = torch.zeros((1, 133))
    for offset, points in ((0, points_left), (21, points_right)):
        for index, point in zip(LEFT_HAND_COCO, points, strict=False):
            uv[0, index + offset] = torch.tensor(point)
            confidence[0, index + offset] = 1.0
    return uv, confidence


def test_coco_wholebody_hand_points_land_in_the_right_slot() -> None:
    """A point on the left wrist (91) and one on the right index tip (112 + 8 = 120 in the 21-point hand order) land in their own slot."""
    from handtrack.labels.coco2d import hand_keypoints

    uv = torch.full((1, 133, 2), torch.nan)
    confidence = torch.zeros((1, 133))
    uv[0, 91], uv[0, 120] = torch.tensor([10.0, 20.0]), torch.tensor([30.0, 40.0])
    confidence[0, 91] = confidence[0, 120] = 1.0
    points, usable = hand_keypoints(uv, confidence)
    assert usable[0, 0].sum() == 1 and usable[0, 1].sum() == 1
    torch.testing.assert_close(points[0, 0][usable[0, 0]], torch.tensor([[10.0, 20.0]]))
    torch.testing.assert_close(points[0, 1][usable[0, 1]], torch.tensor([[30.0, 40.0]]))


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
    assert keep.tolist() == [[True, True]]  # the right box is 2 px wide: positive area, so a target
    assert torch.allclose(targets[0, 0], torch.tensor([0.2, 0.5, 0.2, 0.5]))
    _, strict = box_targets(boxes, torch.tensor([[4, 21]]), 100, 80, DetectorLabelConfig())
    assert strict.tolist() == [[False, True]]  # 4 visible keypoints: not a target


def test_five_visible_points_on_a_narrow_hand_make_a_target() -> None:
    """Pablo's rule is >= 5 visible keypoints; a positive-area box of 2 x 10 px is a target, a zero-width one is not."""
    from handtrack.data.detector_boxes import DetectorLabelConfig, box_targets, point_boxes
    from handtrack.labels.coco2d import counted_keypoints, hand_keypoints

    left = [(40.0 + (i % 2) * 2.0, 30.0 + 2.5 * i) for i in range(5)]  # five points in x 40..42, y 30..40
    points, usable = hand_keypoints(*_coco(left, []))
    visible = counted_keypoints(points, usable, 100, 80).sum(-1)
    boxes = point_boxes(points, usable, 100, 80)
    targets, keep = box_targets(boxes, visible, 100, 80, DetectorLabelConfig())
    assert visible.tolist() == [[5, 0]] and keep.tolist() == [[True, False]]
    torch.testing.assert_close(targets[0, 0], torch.tensor([0.41, 0.4375, 0.02, 0.125]))
    flat = torch.tensor([[[40.0, 30.0, 40.0, 40.0], [math.nan] * 4]])
    assert box_targets(flat, torch.tensor([[5, 0]]), 100, 80, DetectorLabelConfig())[1].tolist() == [[False, False]]


def test_robocap_requires_both_usable_hands_and_expands_five_point_boxes() -> None:
    from handtrack.data.detector_boxes import robocap_frame_targets

    uv, _ = _coco([(20.0 + i * 5, 10.0 + i * 5) for i in range(5)], [])
    views = uv.repeat(4, 1, 1)
    views[2, 91] = torch.nan
    boxes, visible, valid = robocap_frame_targets(views, 1.0, 1.0, 100, 80)
    assert valid.tolist() == [True] * 4
    assert visible.tolist() == [[5, 0], [5, 0], [4, 0], [5, 0]]
    torch.testing.assert_close(boxes[0, 0], torch.tensor([0.3, 0.25, 0.29, 0.3625]))
    assert boxes[2].isnan().all() and boxes[:, 1].isnan().all()
    for bad in (0.0, -1.0, math.nan, math.inf):
        assert not robocap_frame_targets(views, bad, 1.0, 100, 80)[2].any()
        assert not robocap_frame_targets(uv[0].numpy(), 1.0, bad, 100, 80)[2].any()
