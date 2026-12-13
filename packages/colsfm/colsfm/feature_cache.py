"""RaCo features in the same row order as the database keypoints."""

from __future__ import annotations

from dataclasses import dataclass, field

from jaxtyping import Float16, Float32
from numpy import ndarray
from torch import Tensor


@dataclass(frozen=True, slots=True)
class ImageFeatures:
    keypoints_xy: Float32[ndarray, "k 2"]
    descriptors_fp16: Float16[Tensor, "k 128"]
    scores: Float32[ndarray, "k"]


@dataclass(slots=True)
class ResidentFeatureCache:
    images: dict[int, ImageFeatures] = field(default_factory=dict)
    retain_for_loops: bool = True
    """Keep descriptors for loop retrieval and matching after the initial pass."""
