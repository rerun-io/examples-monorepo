"""Relative-depth adapter for the unified MoGe v2 core."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from jaxtyping import Float32, UInt8

from monopriors.depth_utils import depth_to_disparity
from monopriors.models.metric_depth.base_metric_depth import MetricDepthPrediction
from monopriors.models.moge_v2.predictor import MoGeV2GeometryOutput, MoGeV2TorchPredictor
from monopriors.models.relative_depth.base_relative_depth import BaseRelativePredictor, BaseRelativePredictorConfig, RelativeDepthPrediction
from monopriors.third_party.moge.model.v2 import MoGeModel


@dataclass
class MoGeV2RelativeConfig(BaseRelativePredictorConfig):
    """Configuration for MoGe v2 (ViT-L) as a relative-depth predictor."""

    def setup(self, device: Literal["cpu", "cuda"]) -> MoGeV2RelativePredictor:
        """Build the predictor; it shares its network with every other MoGe v2 predictor."""
        return MoGeV2RelativePredictor(device=device)


class MoGeV2RelativePredictor(BaseRelativePredictor[MoGeModel]):
    """MoGe v2 depth beside the relative models; the values are its metric depth, in metres."""

    def __init__(self, device: Literal["cpu", "cuda"]) -> None:
        """Load the unified geometry core.

        Args:
            device: Must be ``"cuda"``; MoGe v2 inference is GPU-only.

        Raises:
            ValueError: If CPU is requested.
        """
        super().__init__()
        if device == "cpu":
            raise ValueError("MoGe v2 predictors require CUDA; device='cpu' is unsupported.")
        self.predictor: MoGeV2TorchPredictor = MoGeV2TorchPredictor(encoder="vitl", heads="geometry")
        self.model: MoGeModel = self.predictor.model

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float32[np.ndarray, "3 3"] | None = None) -> RelativeDepthPrediction:
        """Predict depth; a given ``K_33`` fixes the field of view and is returned unchanged."""
        geometry: MetricDepthPrediction = moge_v2_geometry(self.predictor, rgb, K_33)
        return RelativeDepthPrediction(
            disparity=depth_to_disparity(geometry.depth_meters, focal_length=int(geometry.K_33[0, 0])),
            depth=geometry.depth_meters,
            K_33=geometry.K_33,
            confidence=geometry.confidence,
        )


def moge_v2_geometry(
    predictor: MoGeV2TorchPredictor, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float32[np.ndarray, "3 3"] | None
) -> MetricDepthPrediction:
    """MoGe-2's depth (``inf`` where there is no surface) and camera, solved for the caller's horizontal field of view when given."""
    from monopriors.models.moge_v2.adapters import geometry_to_metric_prediction, rgb_to_cuda_batch

    fov_x: float | None = None if K_33 is None else 2.0 * math.degrees(math.atan(rgb.shape[1] / 2.0 / float(K_33[0, 0])))
    with torch.no_grad():
        output: MoGeV2GeometryOutput = predictor.predict_geometry(rgb_to_cuda_batch(rgb), fov_x=fov_x)
    geometry: MetricDepthPrediction = geometry_to_metric_prediction(output)
    return geometry if K_33 is None else MetricDepthPrediction(depth_meters=geometry.depth_meters, confidence=geometry.confidence, K_33=K_33)
