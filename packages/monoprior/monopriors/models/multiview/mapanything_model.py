"""MapAnything's inputs and outputs in our conventions: metric cameras and depth, with or without known cameras.

The model reads all photos at one size, so each photo is cropped in its centre to their mean shape first, as ViewNeXt's
Space does. It works in the first photo's camera frame and puts the first pixel's centre at (0, 0); this module converts
both ways.

Imported only by the ``mapanything`` backend: ``recipes/map-anything-src`` is installed in few environments.
"""

from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
import torch
from jaxtyping import Bool, Float32, Float64, UInt8
from numpy import ndarray
from PIL import Image
from torch import Tensor
from torchvision.transforms import functional as TF

from monopriors.models.multiview.multiview_predictor import (
    MAPANYTHING_CHECKPOINT_REVISION,
    MAPANYTHING_REPO_ID,
    KnownCameras,
)

LONG_SIDE: Final[int] = 518
"""The model's input resolution: the longest side."""
PATCH: Final[int] = 14
"""The image encoder's patch size; both input sides are multiples of it."""
IMAGENET_MEAN: Final[list[float]] = [0.485, 0.456, 0.406]
IMAGENET_STD: Final[list[float]] = [0.229, 0.224, 0.225]


@dataclass(frozen=True, slots=True)
class MetricGeometry:
    """Cameras and depth of every photo, in metres, on the model's grid."""

    world_T_cam: Float64[ndarray, "n 4 4"]
    """OpenCV camera-to-world poses; the world is the first camera, or the known cameras' own."""
    intrinsics: Float64[ndarray, "n 3 3"]
    """Pinhole intrinsics in pixels of the grid; the first pixel's centre is (0.5, 0.5)."""
    depth: Float32[ndarray, "n h w"]
    """Depth along the camera axis; 0 where the model gives none."""
    confidence: Float32[ndarray, "n h w"]
    """The model's confidence, 1 at the least."""
    valid: Bool[ndarray, "n h w"]
    """False where the model finds no surface, and on depth and normal edges."""
    boxes: list[tuple[int, int, int, int]]
    """The part of each photo that the grid covers: left, top, right, bottom in photo pixels."""


def shared_size(sizes: list[tuple[int, int]]) -> tuple[int, int]:
    """Width and height of the grid for photos of these sizes: their mean aspect ratio, the longest side at 518."""
    aspect: float = float(np.mean([width / height for width, height in sizes]))
    if aspect >= 1:
        return LONG_SIDE, max(1, round(LONG_SIDE / aspect / PATCH)) * PATCH
    return max(1, round(LONG_SIDE * aspect / PATCH)) * PATCH, LONG_SIDE


def crop_box(size: tuple[int, int], aspect: float) -> tuple[int, int, int, int]:
    """The largest centred part of a photo with this aspect ratio, as left, top, right, bottom."""
    width, height = size
    if width / height > aspect:
        kept: int = round(height * aspect)
        left: int = (width - kept) // 2
        return left, 0, left + kept, height
    kept = round(width / aspect)
    top: int = (height - kept) // 2
    return 0, top, width, top + kept


class MapAnythingModel:
    """The loaded model."""

    def __init__(self, *, device: Literal["cuda", "cpu"], local_files_only: bool) -> None:
        self.model: Any = self.load(device=device, local_files_only=local_files_only)

    @staticmethod
    def load(*, device: Literal["cuda", "cpu"], local_files_only: bool) -> Any:
        """Load the pinned checkpoint: a ``mapanything.models.MapAnything``."""
        from mapanything.models import MapAnything

        return MapAnything.from_pretrained(MAPANYTHING_REPO_ID, revision=MAPANYTHING_CHECKPOINT_REVISION, local_files_only=local_files_only).to(device).eval()

    def __call__(self, photos: list[UInt8[ndarray, "_ _ 3"]], known: KnownCameras | None) -> MetricGeometry:
        """Reconstruct the photos together; ``known`` cameras guide the model, which may still move them a little."""
        sizes: list[tuple[int, int]] = [(photo.shape[1], photo.shape[0]) for photo in photos]
        grid_w, grid_h = shared_size(sizes)
        boxes: list[tuple[int, int, int, int]] = [crop_box(size, grid_w / grid_h) for size in sizes]
        views: list[dict[str, Any]] = []
        for index, (photo, (left, top, right, bottom)) in enumerate(zip(photos, boxes, strict=True)):
            resized: Image.Image = Image.fromarray(photo[top:bottom, left:right]).resize((grid_w, grid_h), Image.Resampling.BICUBIC)
            view: dict[str, Any] = {"img": TF.normalize(TF.to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD)[None], "data_norm_type": ["dinov2"]}
            if known is not None:
                intrinsics: Float64[ndarray, "3 3"] = known.intrinsics[index].copy()
                intrinsics[:2, 2] -= (left, top)
                intrinsics[0] *= grid_w / (right - left)
                intrinsics[1] *= grid_h / (bottom - top)
                intrinsics[:2, 2] -= 0.5
                view["intrinsics"] = torch.from_numpy(intrinsics.astype(np.float32))[None]
                view["camera_poses"] = torch.from_numpy(known.world_T_cam[index].astype(np.float32))[None]
                view["is_metric_scale"] = torch.tensor([True])
            views.append(view)
        with torch.no_grad():
            answers: list[dict[str, Tensor]] = self.model.infer(
                views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16", apply_mask=True, mask_edges=True
            )

        def stacked(key: str) -> ndarray:
            return np.concatenate([answer[key].float().numpy(force=True) for answer in answers])

        depth: Float32[ndarray, "n h w"] = stacked("depth_z")[..., 0]
        world_T_cam: Float64[ndarray, "n 4 4"] = stacked("camera_poses").astype(np.float64)
        if known is not None:
            world_T_cam = known.world_T_cam[0] @ world_T_cam
        grid_intrinsics: Float64[ndarray, "n 3 3"] = stacked("intrinsics").astype(np.float64)
        grid_intrinsics[:, :2, 2] += 0.5
        return MetricGeometry(
            world_T_cam=world_T_cam,
            intrinsics=grid_intrinsics,
            depth=depth,
            confidence=stacked("conf"),
            valid=(stacked("mask")[..., 0] > 0) & np.isfinite(depth) & (depth > 0),
            boxes=boxes,
        )
