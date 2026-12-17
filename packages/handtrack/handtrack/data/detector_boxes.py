"""RoboCap hand targets from projected COCO-133 points."""
import math
from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from torch import Tensor

from handtrack.labels.coco2d import counted_keypoints, hand_keypoints


@dataclass(frozen=True, slots=True)
class DetectorLabelConfig:
    """How a hand becomes an RT-DETR box target."""

    min_visible_keypoints: int = 5
    """A hand gets a box with at least this many visible keypoints (of 20)."""
    box_scale: float = 1.0
    """Width and height factor about the box centre before clipping to the image (matches the stock detector's box convention)."""


def point_boxes(points: Float32[Tensor, "*b p 2"], usable: Bool[Tensor, "*b p"], width: int, height: int) -> Float32[Tensor, "*b 4"]:
    """xyxy box of the usable points clipped to the image [0, width] x [0, height]; NaN without a usable point or when the box lies
    wholly outside the image."""
    big: float = float("inf")
    x: Float32[Tensor, "*b p"] = points[..., 0]
    y: Float32[Tensor, "*b p"] = points[..., 1]
    box: Float32[Tensor, "*b 4"] = torch.stack([torch.where(usable, x, big).amin(-1), torch.where(usable, y, big).amin(-1),
                                                torch.where(usable, x, -big).amax(-1), torch.where(usable, y, -big).amax(-1)], dim=-1)
    clipped: Float32[Tensor, "*b 4"] = torch.stack([box[..., 0].clamp(0, width), box[..., 1].clamp(0, height), box[..., 2].clamp(0, width), box[..., 3].clamp(0, height)], dim=-1)
    empty: Bool[Tensor, "*b"] = ~usable.any(-1) | (box[..., 2] < 0) | (box[..., 0] > width) | (box[..., 3] < 0) | (box[..., 1] > height)
    return torch.where(empty[..., None], torch.full_like(clipped, torch.nan), clipped)


def scale_boxes(boxes: Float32[Tensor, "*b 4"], scale: float, width: int, height: int) -> Float32[Tensor, "*b 4"]:
    """Boxes grown (or shrunk) by ``scale`` in width and height about their centres, clipped to the image; NaN stays NaN."""
    centre: Float32[Tensor, "*b 2"] = (boxes[..., :2] + boxes[..., 2:]) / 2
    half: Float32[Tensor, "*b 2"] = (boxes[..., 2:] - boxes[..., :2]) * (scale / 2)
    limit: Float32[Tensor, "2"] = torch.tensor([float(width), float(height)])
    return torch.cat([torch.maximum(centre - half, torch.zeros(2)), torch.minimum(centre + half, limit)], dim=-1)


def box_targets(boxes: Float32[Tensor, "n 2 4"], visible: Int64[Tensor, "n 2"], width: int, height: int, config: DetectorLabelConfig
                ) -> tuple[Float32[Tensor, "n 2 4"], Bool[Tensor, "n 2"]]:
    """Per image and hand slot: the target box as normalised cxcywh (the HF RT-DETR loss format, after ``box_scale``) and whether the
    hand is a target (enough visible keypoints and a finite box of positive area)."""
    scaled: Float32[Tensor, "n 2 4"] = scale_boxes(boxes, config.box_scale, width, height)
    size: Float32[Tensor, "n 2 2"] = scaled[..., 2:] - scaled[..., :2]
    target: Bool[Tensor, "n 2"] = (visible >= config.min_visible_keypoints) & torch.isfinite(scaled).all(-1) & (size > 0).all(-1)
    scale: Float32[Tensor, "4"] = torch.tensor([float(width), float(height), float(width), float(height)])
    cxcywh: Float32[Tensor, "n 2 4"] = torch.cat([(scaled[..., :2] + scaled[..., 2:]) / 2, size], dim=-1) / scale
    return torch.where(target[..., None], cxcywh, torch.full_like(cxcywh, torch.nan)), target


def robocap_frame_targets(
    uv: Float32[Tensor, "4 133 2"] | Float32[Tensor, "133 2"] | Float32[ndarray, "4 133 2"] | Float32[ndarray, "133 2"],
    conf_left: float,
    conf_right: float,
    width: int,
    height: int,
) -> tuple[Float32[Tensor, "c 2 4"], Int64[Tensor, "c 2"], Bool[Tensor, "c"]]:
    """Return normalized boxes, visible counts and image trust for one or four camera views.

    GSI assigns unit confidence to each finite joint. Both is_usable flags must be positive
    (label_fields.hand_trust) because an untrusted hand could otherwise become a false negative.
    """
    views: Float32[Tensor, "c 133 2"] = torch.as_tensor(uv, device="cpu").reshape(-1, 133, 2)
    points, usable = hand_keypoints(views, torch.ones_like(views[..., 0]))
    visible: Int64[Tensor, "c 2"] = counted_keypoints(points, usable, width, height).sum(-1)
    boxes: Float32[Tensor, "c 2 4"] = point_boxes(points, usable, width, height)
    targets, _ = box_targets(boxes, visible, width, height, DetectorLabelConfig(box_scale=1.45))
    trusted: bool = all(math.isfinite(value) and value > 0 for value in (conf_left, conf_right))
    return targets, visible, torch.full((len(views),), trusted, dtype=torch.bool)
