"""Box labels for the EgoHand RT-DETR hand detector from the 2D-keypoint datasets (GSI RoboCap-10k, Gen-HumanEgo).

Per camera image and hand (slot 0 = the wearer's left hand, 1 = right; RT-DETR class = slot + 1):

* the keypoint box: the stored ``coco133_uv_projected`` hand keypoints that are finite and confident (inside the image or not), as an
  axis-aligned box clipped to the image;
* the mesh box (``coco133_mesh`` labels): the projected hand-mesh vertices in front of the camera, clipped to the image;
* the visible count: keypoints that are finite, confident, inside the image and (with meshes) not behind the other hand's mesh, the
  counting rule of ``labels.coco2d.coco133_hands`` (20 COCO keypoints per hand, no palm centre).

A hand gets a box when its visible count reaches ``DetectorLabelConfig.min_visible_keypoints`` (default 5, so mostly hidden hands are
boxed too); this threshold is the detector's own and leaves ``labels.validity.MIN_VISIBLE_KEYPOINTS`` (17, KeyNet and DetNet) alone.
The trust rules are mix-2's (``label_fields.hand_trust``, mesh trust): an image whose hands are not both trusted is dropped, because an
untrusted hand may be in the image without a box.
"""

from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from torch import Tensor

from handtrack.data.label_fields import LabelColumns, LabelRows, hand_trust, mesh_rows, world_from_rig
from handtrack.labels.coco2d import COCO_SLOTS, RIGHT_HAND_SLOT_OFFSET

BoxSource: TypeAlias = Literal["keypoints", "mesh"]


@dataclass(frozen=True, slots=True)
class DetectorLabelConfig:
    """How a hand becomes an RT-DETR box target."""

    min_visible_keypoints: int = 5
    """A hand gets a box with at least this many visible keypoints (of 20)."""
    box_source: BoxSource = "keypoints"
    box_scale: float = 1.0
    """Width and height factor about the box centre before clipping to the image (matches the stock detector's box convention)."""
    min_box_px: float = 4.0
    """Boxes narrower or shorter than this (source pixels, after clipping) are dropped."""


def hand_keypoints(uv: Float32[Tensor, "n 133 2"], confidence: Float32[Tensor, "n 133"]) -> tuple[Float32[Tensor, "n 2 21 2"], Bool[Tensor, "n 2 21"]]:
    """Both hands' COCO-133 keypoints in our landmark order (``COCO_SLOTS``; landmark 20, the palm centre, is NaN) and which are finite
    and confident."""
    slots: Int64[Tensor, "20"] = torch.tensor(list(COCO_SLOTS))
    landmarks: Int64[Tensor, "20"] = torch.tensor(list(COCO_SLOTS.values()))
    points: Float32[Tensor, "n 2 21 2"] = torch.full((uv.shape[0], 2, 21, 2), torch.nan)
    weight: Float32[Tensor, "n 2 21"] = torch.zeros((uv.shape[0], 2, 21))
    for side in (0, 1):
        points[:, side, landmarks] = uv[:, slots + side * RIGHT_HAND_SLOT_OFFSET].float()
        weight[:, side, landmarks] = confidence[:, slots + side * RIGHT_HAND_SLOT_OFFSET].float()
    return points, points.isfinite().all(dim=-1) & (weight > 0)


def visible_keypoints(points: Float32[Tensor, "n 2 21 2"], usable: Bool[Tensor, "n 2 21"], width: int, height: int,
                      hidden: Bool[Tensor, "n 2 21"] | None) -> Int64[Tensor, "n 2"]:
    """Usable keypoints inside the image (pixel centres at integers, as ``coco133_hands``) and not ``hidden``."""
    inside: Bool[Tensor, "n 2 21"] = (points[..., 0] >= -0.5) & (points[..., 0] < width - 0.5) & (points[..., 1] >= -0.5) & (points[..., 1] < height - 0.5)
    counted: Bool[Tensor, "n 2 21"] = usable & inside if hidden is None else usable & inside & ~hidden
    return counted.sum(dim=-1)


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
    hand is a target (enough visible keypoints and a box of at least ``min_box_px``)."""
    scaled: Float32[Tensor, "n 2 4"] = scale_boxes(boxes, config.box_scale, width, height)
    size: Float32[Tensor, "n 2 2"] = scaled[..., 2:] - scaled[..., :2]
    target: Bool[Tensor, "n 2"] = (visible >= config.min_visible_keypoints) & torch.isfinite(scaled).all(-1) & (size >= config.min_box_px).all(-1)
    scale: Float32[Tensor, "4"] = torch.tensor([float(width), float(height), float(width), float(height)])
    cxcywh: Float32[Tensor, "n 2 4"] = torch.cat([(scaled[..., :2] + scaled[..., 2:]) / 2, size], dim=-1) / scale
    return torch.where(target[..., None], cxcywh, torch.full_like(cxcywh, torch.nan)), target


@dataclass(frozen=True, slots=True)
class BoxLabels:
    """Every camera's box labels for the k frames of one segment's ``LabelRows`` (source pixels, xyxy, NaN where none)."""

    image_valid: Bool[Tensor, "k c"]
    """Both hands trusted and the camera has keypoints for the frame: False drops the image."""
    keypoint_boxes: Float32[Tensor, "k c 2 4"]
    mesh_boxes: Float32[Tensor, "k c 2 4"] | None
    """``coco133_mesh`` labels only."""
    visible: Int64[Tensor, "k c 2"]
    image_size: Int64[Tensor, "c 2"]
    """(width, height) per camera."""

    def boxes(self, source: BoxSource) -> Float32[Tensor, "k c 2 4"]:
        if source == "keypoints":
            return self.keypoint_boxes
        if self.mesh_boxes is None:
            raise ValueError("mesh boxes need coco133_mesh labels (the hand_mesh layer)")
        return self.mesh_boxes


def box_row_labels(cameras: tuple[str, ...], columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"] | None,
                   min_score: float | None) -> BoxLabels:
    """Box labels of one segment's frames from their label ``Field`` rows (``label_fields``), as ``rerun_source.coco133_row_labels``
    reads them: ``faces`` given (``coco133_mesh``) adds mesh trust, mesh boxes and other-hand occlusion of keypoints."""
    count: int = len(rows.frames)
    sizes: list[tuple[int, int]] = [tuple(int(v) for v in statics[f"{c}/pinhole:Pinhole:resolution"][0].as_py()[0]) for c in cameras]  # pyrefly: ignore[bad-assignment]
    trusted: Bool[ndarray, "k 2"] = hand_trust(rows, columns, min_score)
    hidden: Bool[Tensor, "k c 2 21"] | None = None
    mesh_boxes: Float32[Tensor, "k c 2 4"] | None = None
    if faces is not None and count:
        hidden, mesh_boxes, mesh_trusted = mesh_box_labels(cameras, columns, rows, statics, faces)
        trusted = trusted & mesh_trusted.numpy()
    image_valid: Bool[Tensor, "k c"] = torch.zeros((count, len(cameras)), dtype=torch.bool)
    boxes: Float32[Tensor, "k c 2 4"] = torch.full((count, len(cameras), 2, 4), torch.nan)
    visible: Int64[Tensor, "k c 2"] = torch.zeros((count, len(cameras), 2), dtype=torch.int64)
    for c, (width, height) in enumerate(sizes):
        usable_row: Bool[ndarray, "k"] = rows.has(columns.uv[c]) & rows.has(columns.uv_weight[c])
        uv: Float32[ndarray, "k 133 2"] = np.where(usable_row[:, None, None], rows.values(columns.uv[c]), np.float32(np.nan))
        weight: Float32[ndarray, "k 133"] = np.where(usable_row[:, None], rows.values(columns.uv_weight[c]), np.float32(0.0))
        points, usable = hand_keypoints(torch.from_numpy(uv), torch.from_numpy(weight))
        visible[:, c] = visible_keypoints(points, usable, width, height, None if hidden is None else hidden[:, c])
        boxes[:, c] = point_boxes(points, usable, width, height)
        image_valid[:, c] = torch.from_numpy(trusted.all(axis=1) & usable_row)
    return BoxLabels(image_valid=image_valid, keypoint_boxes=boxes, mesh_boxes=mesh_boxes, visible=visible, image_size=torch.tensor(sizes, dtype=torch.int64))


def mesh_box_labels(cameras: tuple[str, ...], columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"]
                    ) -> tuple[Bool[Tensor, "k c 2 21"], Float32[Tensor, "k c 2 4"], Bool[Tensor, "k 2"]]:
    """Keypoints hidden by the other hand's mesh, mesh boxes (vertices in front of the camera, clipped to its image) and per-hand mesh
    trust (a whole finite mesh and a rig pose), as ``rerun_source._mesh_labels`` with boxes for circles."""
    from handtrack.data.catalog import _generic_model
    from handtrack.data.keynet_rerun import coco3d_rig, coco_landmarks, palm_coefficients
    from handtrack.data.mesh_views import hidden_by_other_hand, to_cameras
    from handtrack.geometry.camera import in_front, project

    rig, _ = coco3d_rig(statics, cameras, "detector boxes")
    pose: Float32[Tensor, "k 4 4"] = torch.from_numpy(world_from_rig(rows, columns))
    posed: Bool[Tensor, "k"] = torch.isfinite(pose).all(dim=-1).all(dim=-1)
    stacked, finite = mesh_rows(rows, columns)
    vertices_cam: Float32[Tensor, "k c 2 v 3"] = to_cameras(rig, pose, torch.from_numpy(stacked))
    xyz, xyz_weight = columns.world()
    weight: Float32[ndarray, "k 133"] = np.where((rows.has(xyz) & rows.has(xyz_weight))[:, None], rows.values(xyz_weight), np.float32(0.0))
    points, _ = coco_landmarks(torch.from_numpy(rows.values(xyz)), torch.from_numpy(weight), palm_coefficients(_generic_model().landmark_rest_positions.float()))
    hidden: Bool[Tensor, "k c 2 21"] = hidden_by_other_hand(to_cameras(rig, pose, points), vertices_cam, faces)
    frames, count, _, vertex_count, _ = vertices_cam.shape
    pixels: Float32[Tensor, "k c 2 v 2"] = project(rig, vertices_cam.reshape(frames, count, 2 * vertex_count, 3)).reshape(frames, count, 2, vertex_count, 2)
    front: Bool[Tensor, "k c 2 v"] = in_front(vertices_cam) & torch.isfinite(pixels).all(dim=-1)
    boxes: Float32[Tensor, "k c 2 4"] = torch.stack([point_boxes(pixels[:, c], front[:, c], int(w), int(h)) for c, (w, h) in enumerate(rig.image_size.tolist())], dim=1)
    return hidden, boxes, torch.from_numpy(finite) & posed[:, None]


__all__ = ("BoxLabels", "BoxSource", "DetectorLabelConfig", "box_row_labels", "box_targets", "hand_keypoints", "mesh_box_labels", "point_boxes",
           "scale_boxes", "visible_keypoints")
