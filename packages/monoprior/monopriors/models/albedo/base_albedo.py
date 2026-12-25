from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, Literal, TypeVar

import numpy as np
from jaxtyping import Float32, UInt8

from monopriors.models._protocols import DeviceMovable

ModelT = TypeVar("ModelT", bound=DeviceMovable)


@dataclass
class AlbedoPrediction:
    """Surface colour without light and shadow."""

    albedo_hw3: Float32[np.ndarray, "h w 3"]
    """Linear RGB reflectance in [0, 1]; use ``linear_to_srgb`` to show it."""


class BaseAlbedoPredictor(ABC, Generic[ModelT]):
    """Single-image albedo predictor."""

    model: ModelT

    @abstractmethod
    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"]) -> AlbedoPrediction:
        """Predict the albedo of a uint8 sRGB photo."""
        raise NotImplementedError

    def set_model_device(self, device: Literal["cpu", "cuda"] = "cuda") -> None:
        self.model.to(device)


@dataclass
class BaseAlbedoPredictorConfig(ABC):
    """Base configuration for an albedo predictor."""

    @abstractmethod
    def setup(self, device: Literal["cpu", "cuda"]) -> BaseAlbedoPredictor:
        """Build the configured predictor on one device."""
        raise NotImplementedError


def linear_to_srgb(linear: Float32[np.ndarray, "h w 3"]) -> UInt8[np.ndarray, "h w 3"]:
    """Encode linear RGB in [0, 1] as uint8 sRGB."""
    srgb: Float32[np.ndarray, "h w 3"] = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.round(srgb * 255.0).astype(np.uint8)
