"""People in every camera of one frame: boxes, scores and CLIP appearance features for the identity policies."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray

from posekit.models import ClipIdentityConfig, DetectorConfig, RtDetrDetectorConfig, YoloDetectorConfig, YoloxDetectorConfig
from posekit.models.sam3_segmenter import Sam3PersonDetectorConfig

PersonDetectorConfig: TypeAlias = DetectorConfig | Sam3PersonDetectorConfig
"""Any person detector; only SAM 3 gives masks."""
MAX_BOX_FRAME_FRACTION: float = 0.9
"""Detections whose box covers this much of the frame are dropped: on a near-black frame RT-DETR returns a whole-frame
"person" (score 0.5-0.7, MammaEval Solo_Dancing frame 0), and a bootstrap on it fits a ghost for seconds. A real
person that fills a camera's frame gives that camera nothing to triangulate either."""


@dataclass(slots=True)
class PersonDetections:
    """Person detections for one frame, sorted by descending confidence."""

    boxes_xyxy: Float32[ndarray, "n 4"]
    """Pixel-space boxes ``[x1, y1, x2, y2]`` in the detection frame's resolution."""
    scores: Float32[ndarray, "n"]
    """Detector confidence per box."""
    features: Float32[torch.Tensor, "n d"]
    """CLIP appearance embedding of each box (CPU, unnormalized), same order as ``boxes_xyxy``."""
    masks: Bool[torch.Tensor, "n h w"] | None = None
    """Instance masks in the same order, from a detector that makes them."""

    def __len__(self) -> int:
        return int(self.boxes_xyxy.shape[0])

    @property
    def centers_xy1(self) -> Float32[ndarray, "n 3"]:
        """Homogeneous box centers ``[cx, cy, 1]`` (epipolar reference points)."""
        centers: Float32[ndarray, "n 3"] = np.ones((len(self), 3), dtype=np.float32)
        centers[:, 0] = (self.boxes_xyxy[:, 0] + self.boxes_xyxy[:, 2]) / 2.0
        centers[:, 1] = (self.boxes_xyxy[:, 1] + self.boxes_xyxy[:, 3]) / 2.0
        return centers


def bbox_iou_xyxy(box_a: Float32[ndarray, "4"], box_b: Float32[ndarray, "4"]) -> float:
    """IoU of two ``[x1, y1, x2, y2]`` boxes (original ``_bbox_iou_xyxy``)."""
    ix1: float = max(float(box_a[0]), float(box_b[0]))
    iy1: float = max(float(box_a[1]), float(box_b[1]))
    ix2: float = min(float(box_a[2]), float(box_b[2]))
    iy2: float = min(float(box_a[3]), float(box_b[3]))
    inter: float = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a: float = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b: float = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union: float = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class PersonFinder:
    """Person detector and appearance encoder over all cameras."""

    def __init__(self, detector: PersonDetectorConfig, device: str) -> None:
        """Load both models on ``device``."""
        self.detector = place_detector(detector, device).setup()
        self.encoder = ClipIdentityConfig(device=device).setup()

    def __call__(self, frames: list[UInt8[torch.Tensor, "3 h w"]]) -> list[PersonDetections]:
        """Person boxes and CLIP features in every camera: one detector call and one CLIP call for all cameras."""
        frames_rgb: UInt8[torch.Tensor, "c h w 3"] = torch.stack(frames).permute(0, 2, 3, 1).contiguous()
        boxes = self.detector(frames_rgb)
        features: Float32[torch.Tensor, "n d"] = self.encoder(frames_rgb, boxes).cpu()
        xyxy: Float32[ndarray, "n 4"] = boxes.xyxy_numpy()
        scores: Float32[ndarray, "n"] = boxes.scores.cpu().numpy()
        cams: ndarray = boxes.frame_indices.cpu().numpy()
        h, w = frames_rgb.shape[1:3]
        covered: Float32[ndarray, "n"] = (np.clip(xyxy[:, 2], 0, w) - np.clip(xyxy[:, 0], 0, w)) * (np.clip(xyxy[:, 3], 0, h) - np.clip(xyxy[:, 1], 0, h))
        plausible: ndarray = covered < MAX_BOX_FRAME_FRACTION * h * w
        detections: list[PersonDetections] = []
        for cam_idx in range(len(frames)):
            rows: ndarray = np.flatnonzero((cams == cam_idx) & plausible)
            rows = rows[np.argsort(-scores[rows], kind="stable")]
            order: torch.Tensor = torch.as_tensor(rows, dtype=torch.long)
            detections.append(
                PersonDetections(
                    boxes_xyxy=xyxy[rows],
                    scores=scores[rows],
                    features=features[order],
                    masks=None if boxes.masks is None else boxes.masks[order.to(boxes.masks.device)],
                )
            )
        return detections


def place_detector(detector: PersonDetectorConfig, device: str) -> PersonDetectorConfig:
    """``detector`` on the tracker's ``device``: the torch detectors' ``device`` and the ONNX backend's ordinal (a TensorRT
    backend runs on the current device). The detector config's own default is ``cuda``, which differs from an
    indexed tracker device and would put weights and frames on different GPUs."""
    from trtkit.backends import OnnxBackendConfig

    if isinstance(detector, RtDetrDetectorConfig | YoloDetectorConfig | Sam3PersonDetectorConfig):
        return dataclasses.replace(detector, device=device)
    target: torch.device = torch.device(device)
    if isinstance(detector, YoloxDetectorConfig) and isinstance(detector.backend, OnnxBackendConfig) and target.type == "cuda":
        return dataclasses.replace(detector, backend=dataclasses.replace(detector.backend, device_id=target.index or 0))
    return detector
