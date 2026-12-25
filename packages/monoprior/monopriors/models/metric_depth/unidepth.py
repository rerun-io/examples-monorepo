from __future__ import annotations

from dataclasses import dataclass
from timeit import default_timer as timer
from typing import Literal

import numpy as np
import torch
from einops import rearrange
from jaxtyping import Float, UInt8

from monopriors.models.metric_depth.base_metric_depth import (
    BaseMetricPredictor,
    BaseMetricPredictorConfig,
    MetricDepthPrediction,
)
from monopriors.models.relative_depth.unidepth import predicted_error_to_confidence
from monopriors.third_party.unidepth import UniDepthBackbone, UniDepthPredictions, UniDepthV2


@dataclass
class UniDepthMetricConfig(BaseMetricPredictorConfig):
    """Configuration for UniDepth metric-depth prediction."""

    backbone: UniDepthBackbone = "vitl14"
    """DINOv2 backbone size."""

    def setup(self, device: Literal["cpu", "cuda"]) -> UniDepthMetricPredictor:
        """Build the configured UniDepth metric predictor on one device."""
        return UniDepthMetricPredictor(device=device, backbone=self.backbone)


class UniDepthMetricPredictor(BaseMetricPredictor[UniDepthV2]):
    def __init__(
        self,
        device: Literal["cpu", "cuda"],
        backbone: UniDepthBackbone = "vitl14",
    ):
        super().__init__()
        print("Loading UniDepth model...")
        start = timer()
        self.model = UniDepthV2.from_pretrained(backbone).to(device)
        self.model.resolution_level = 0
        print(f"UniDepth model loaded. Time: {timer() - start:.2f}s")

    def __call__(
        self,
        rgb: UInt8[np.ndarray, "h w 3"],
        K_33: Float[np.ndarray, "3 3"] | None,
    ) -> MetricDepthPrediction:
        # Load the RGB image and the normalization will be taken care of by the model
        # rgb = torch.from_numpy(rgb).permute(2, 0, 1)  # C, H, W
        rgb_chw: UInt8[np.ndarray, "3 h w"] = rearrange(rgb, "h w c -> c h w")
        rgb_tensor: UInt8[torch.Tensor, "3 h w"] = torch.from_numpy(rgb_chw)

        if K_33 is None:
            predictions: UniDepthPredictions = self.model.infer(rgb_tensor)
        else:
            K_33_tensor: Float[torch.Tensor, "3 3"] = torch.from_numpy(K_33)
            predictions = self.model.infer(rgb_tensor, K_33_tensor)

        depth_b1hw: Float[torch.Tensor, "b 1 h w"] = predictions["depth"]
        K_b33: Float[torch.Tensor, "b 3 3"] = predictions["intrinsics"]
        conf_b1hw: Float[torch.Tensor, "b 1 h w"] = predictions["confidence"]

        assert depth_b1hw.shape[0] == 1, "Batch size must be 1"

        conf_b1hw = predicted_error_to_confidence(conf_b1hw)

        # convert to numpy and rearrange
        depth_hw = rearrange(depth_b1hw, "1 1 h w -> h w").numpy(force=True)
        conf_hw = rearrange(conf_b1hw, "1 1 h w -> h w").numpy(force=True)
        # rearrange doesn't work here?
        K_33_np: Float[np.ndarray, "3 3"] = K_b33.squeeze(0).numpy(force=True)

        metric_pred = MetricDepthPrediction(
            depth_meters=depth_hw,
            confidence=conf_hw,
            K_33=K_33_np,
        )

        return metric_pred
