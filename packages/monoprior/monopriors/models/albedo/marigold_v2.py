"""Marigold V2 albedo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from einops import rearrange
from jaxtyping import Float32, UInt8
from torch import Tensor

from monopriors.models.albedo.base_albedo import AlbedoPrediction, BaseAlbedoPredictor, BaseAlbedoPredictorConfig
from monopriors.models.marigold_v2 import DEFAULT_BACKEND, DEFAULT_PRECISION, MarigoldV2, MarigoldV2Backend, MarigoldV2Precision, shared_marigold_v2


@dataclass
class MarigoldV2AlbedoConfig(BaseAlbedoPredictorConfig):
    """Configuration for Marigold V2 albedo; needs a monoprior environment (diffusers, peft, bitsandbytes)."""

    backend: MarigoldV2Backend = DEFAULT_BACKEND
    """``tensorrt`` is the fastest; its first use on a machine builds an engine for about 10 minutes. ``torch`` starts at once."""
    precision: MarigoldV2Precision = DEFAULT_PRECISION
    """``fp8`` is the faster one, ``nf4`` the arithmetic of the authors and the smaller one (``torch`` only)."""

    def setup(self, device: Literal["cpu", "cuda"]) -> MarigoldV2AlbedoPredictor:
        """Build the predictor on the backbone shared by all Marigold V2 predictors."""
        return MarigoldV2AlbedoPredictor(device=device, backend=self.backend, precision=self.precision)


class MarigoldV2AlbedoPredictor(BaseAlbedoPredictor[MarigoldV2]):
    """Marigold V2 albedo."""

    def __init__(
        self, device: Literal["cpu", "cuda"], backend: MarigoldV2Backend = DEFAULT_BACKEND, precision: MarigoldV2Precision = DEFAULT_PRECISION
    ) -> None:
        """Take the shared backbone, loading it if no other predictor holds it."""
        super().__init__()
        self.model: MarigoldV2 = shared_marigold_v2(device, backend, precision)

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"]) -> AlbedoPrediction:
        """Predict linear RGB albedo."""
        return pixels_to_albedo(self.model.predict_pixels(rgb, ("albedo",))["albedo"])


def pixels_to_albedo(pixels: Float32[Tensor, "3 h w"]) -> AlbedoPrediction:
    """The raw pixels are linear reflectance mapped to [-1, 1]."""
    return AlbedoPrediction(albedo_hw3=rearrange(((pixels + 1.0) / 2.0).clamp(0.0, 1.0), "c h w -> h w c").numpy(force=True))
