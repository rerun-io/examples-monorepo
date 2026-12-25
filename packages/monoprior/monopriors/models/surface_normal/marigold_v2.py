"""Marigold V2 surface normals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from jaxtyping import Float, Float32, UInt8
from torch import Tensor

from monopriors.models.marigold_v2 import DEFAULT_BACKEND, DEFAULT_PRECISION, MarigoldV2, MarigoldV2Backend, MarigoldV2Precision, shared_marigold_v2
from monopriors.models.surface_normal.base_normal_model import BaseNormalPredictor, BaseNormalPredictorConfig, SurfaceNormalPrediction


@dataclass
class MarigoldV2NormalConfig(BaseNormalPredictorConfig):
    """Configuration for Marigold V2 normals; needs a monoprior environment (diffusers, peft, bitsandbytes)."""

    backend: MarigoldV2Backend = DEFAULT_BACKEND
    """``tensorrt`` is the fastest; its first use on a machine builds an engine for about 10 minutes. ``torch`` starts at once."""
    precision: MarigoldV2Precision = DEFAULT_PRECISION
    """``fp8`` is the faster one, ``nf4`` the arithmetic of the authors and the smaller one (``torch`` only)."""

    def setup(self, device: Literal["cpu", "cuda"]) -> MarigoldV2NormalPredictor:
        """Build the predictor on the backbone shared by all Marigold V2 predictors."""
        return MarigoldV2NormalPredictor(device=device, backend=self.backend, precision=self.precision)


class MarigoldV2NormalPredictor(BaseNormalPredictor[MarigoldV2]):
    """Marigold V2 normals in the axes of MoGe-2's: x right, y down, z forward."""

    def __init__(
        self, device: Literal["cpu", "cuda"], backend: MarigoldV2Backend = DEFAULT_BACKEND, precision: MarigoldV2Precision = DEFAULT_PRECISION
    ) -> None:
        """Take the shared backbone, loading it if no other predictor holds it."""
        super().__init__()
        self.model: MarigoldV2 = shared_marigold_v2(device, backend, precision)

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float[np.ndarray, "3 3"] | None = None) -> SurfaceNormalPrediction:
        """Predict unit normals; ``K_33`` is ignored. The model has no validity mask, so confidence is one everywhere."""
        return pixels_to_normal(self.model.predict_pixels(rgb, ("normals",))["normals"])


def pixels_to_normal(pixels: Float32[Tensor, "3 h w"]) -> SurfaceNormalPrediction:
    """Unit normals from the raw pixels, turned from x right, y up, z to the viewer into x right, y down, z forward."""
    normal: Float32[Tensor, "3 h w"] = F.normalize(pixels, dim=0) * torch.tensor([1.0, -1.0, -1.0], device=pixels.device)[:, None, None]
    return SurfaceNormalPrediction(
        normal_hw3=rearrange(normal, "c h w -> h w c").numpy(force=True),
        confidence_hw1=np.ones((*pixels.shape[1:], 1), dtype=np.float32),
    )
