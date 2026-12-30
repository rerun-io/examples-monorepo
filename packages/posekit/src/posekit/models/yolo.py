"""Ultralytics YOLO person detector (YOLOv12-X by default).

Runs Ultralytics' own pre/postprocessing per frame on a BGR host copy (its letterbox and NMS), keeps the person
class above ``score_thr`` and suppresses boxes overlapping a higher-scored one at ``dedup_iou`` or more (the
original MAMMA segmentation stage's rule). Meant for sparse detection (bootstrap, periodic re-detects), so the
per-frame host copy is acceptable; TensorRT is not wired.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torchvision
from jaxtyping import UInt8
from torch import Tensor

from posekit.models.base import PersonDetector
from posekit.predictions import BoxDetections, validate_frames_rgb

DEFAULT_WEIGHTS: str = "yolo12x.pt"
"""The default checkpoint."""
WEIGHTS_REPO: str = "pablovela5620/mamma-streaming-data"
"""Hugging Face dataset with ``weights/yolo/<DEFAULT_WEIGHTS>``; Ultralytics itself would download into the current directory."""


@dataclass(frozen=True, slots=True)
class YoloDetectorConfig:
    """Ultralytics YOLO person detector configuration."""

    weights: Path | str = DEFAULT_WEIGHTS
    """Checkpoint path, or an Ultralytics model name; the default is downloaded once into the Hugging Face cache."""
    score_thr: float = 0.5
    """Minimum person confidence."""
    dedup_iou: float = 0.75
    """A box overlapping a higher-scored kept box by this IoU or more is dropped."""
    device: str = "cuda"
    """Inference device."""

    def setup(self) -> "YoloDetector":
        """Load the checkpoint and return a ready detector."""
        return YoloDetector(self)


def resolve_weights(weights: Path | str) -> str:
    """What Ultralytics loads: :data:`DEFAULT_WEIGHTS` from the Hugging Face cache unless it lies here, anything else as it is."""
    from huggingface_hub import hf_hub_download

    if str(weights) == DEFAULT_WEIGHTS and not Path(weights).exists():
        return hf_hub_download(WEIGHTS_REPO, f"weights/yolo/{DEFAULT_WEIGHTS}", repo_type="dataset")
    return str(weights)


class YoloDetector(PersonDetector):
    """Ultralytics YOLO person detector."""

    def __init__(self, config: YoloDetectorConfig) -> None:
        from ultralytics import YOLO

        self.config: YoloDetectorConfig = config
        self.model = YOLO(resolve_weights(config.weights), verbose=False)
        self.model.to(config.device)

    @torch.inference_mode()
    def __call__(self, frames_rgb: UInt8[Tensor, "b h w 3"]) -> BoxDetections:
        """Detect persons across a frame batch; boxes per frame come sorted by descending score."""
        validate_frames_rgb(frames_rgb)
        device: torch.device = frames_rgb.device
        boxes: list[Tensor] = []
        scores: list[Tensor] = []
        frame_indices: list[Tensor] = []
        for index, frame in enumerate(frames_rgb.cpu().numpy()):
            # Ultralytics reads numpy arrays as BGR; one image gives one Results (loosely typed upstream).
            results: Any = self.model(frame[:, :, ::-1], verbose=False)
            result: Any = results[0]
            assert result.boxes is not None, "YOLO detection returns boxes"
            keep: Tensor = (result.boxes.cls == 0) & (result.boxes.conf >= self.config.score_thr)
            xyxy: Tensor = result.boxes.xyxy[keep].float()
            conf: Tensor = result.boxes.conf[keep].float()
            # torchvision's nms suppresses IoU > threshold (the original rule dropped IoU >= threshold; equal except on exact ties).
            kept: Tensor = torchvision.ops.nms(xyxy, conf, self.config.dedup_iou)
            boxes.append(xyxy[kept].to(device))
            scores.append(conf[kept].to(device))
            frame_indices.append(torch.full((int(kept.shape[0]),), index, dtype=torch.long, device=device))
        if not boxes:
            return BoxDetections.empty(device)
        return BoxDetections(xyxy=torch.cat(boxes), scores=torch.cat(scores), frame_indices=torch.cat(frame_indices))
