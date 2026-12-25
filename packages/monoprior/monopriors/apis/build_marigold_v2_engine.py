"""Build Marigold V2's TensorRT engine on this machine, or measure the activation ranges that its scales come from."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
from einops import repeat
from jaxtyping import Float64, UInt8
from numpy import ndarray
from PIL import Image
from scipy.ndimage import gaussian_filter
from torch import Tensor

from monopriors.models.marigold_v2 import MARIGOLD_V2_OUTPUTS, AdaptedLinear, MarigoldV2
from monopriors.models.marigold_v2_engine import RANGES_PATH, ActivationRanges, ensure_marigold_v2_engine, write_ranges

CALIBRATION_SHAPES_WH: tuple[tuple[int, int], ...] = ((1536, 512), (512, 1536), (1024, 1024), (1536, 1536), (320, 240), (1536, 256))
"""Sizes and shapes far from an ordinary photo."""


@dataclass
class Config:
    """Configuration of the engine build and of the calibration."""

    calibration_dir: Path | None = None
    """Measure the activation ranges on the photos of this folder instead of building; a build does not need it. Needs a Blackwell GPU:
    the committed ranges come from PyTorch's FP8."""
    ranges_path: Path = RANGES_PATH
    """Where a calibration writes the ranges. The engine is built from the default, the committed file."""


def main(config: Config) -> None:
    """Build the engine now rather than on the first use of Marigold V2, or measure the ranges it is built from."""
    if config.calibration_dir is None:
        print(f"Marigold V2's engine is ready: {ensure_marigold_v2_engine()}")
        return
    photos: dict[str, UInt8[ndarray, "h w 3"]] = calibration_photos(config.calibration_dir)
    ranges: ActivationRanges = measure_ranges(MarigoldV2.from_pretrained("torch", "fp8", compiled=False), photos)
    write_ranges(ranges, sorted(photos), config.ranges_path)
    print(f"Wrote the ranges of {len(photos)} images to {config.ranges_path}. An engine with new ranges has to be built again.")


def dark(rgb: UInt8[ndarray, "h w 3"]) -> UInt8[ndarray, "h w 3"]:
    """3 % of the light, with sensor noise."""
    light: Float64[ndarray, "h w 3"] = (rgb / 255.0) ** 2.2 * 0.03
    light = light + np.random.default_rng(0).normal(0.0, 0.0015, rgb.shape)
    return (np.clip(light, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)


def overexposed(rgb: UInt8[ndarray, "h w 3"]) -> UInt8[ndarray, "h w 3"]:
    """Six times the light."""
    return (np.clip((rgb / 255.0) ** 2.2 * 6.0, 0.0, 1.0) ** (1.0 / 2.2) * 255.0).astype(np.uint8)


def low_contrast(rgb: UInt8[ndarray, "h w 3"]) -> UInt8[ndarray, "h w 3"]:
    """8 % of the contrast around middle gray."""
    return (118.0 + (rgb.astype(np.float64) - 128.0) * 0.08).clip(0.0, 255.0).astype(np.uint8)


def sketch(rgb: UInt8[ndarray, "h w 3"]) -> UInt8[ndarray, "h w 3"]:
    """The edges as dark lines on white."""
    gray: Float64[ndarray, "h w"] = rgb.mean(axis=-1)
    edges: Float64[ndarray, "h w"] = np.hypot(gaussian_filter(gray, 1.2, order=(0, 1)), gaussian_filter(gray, 1.2, order=(1, 0)))
    return repeat(255.0 - np.clip(edges * 14.0, 0.0, 255.0), "h w -> h w 3").astype(np.uint8)


HARD_PHOTOS: dict[str, Callable[[UInt8[ndarray, "h w 3"]], UInt8[ndarray, "h w 3"]]] = {
    "dark": dark,
    "over": overexposed,
    "low": low_contrast,
    "sketch": sketch,
}
"""Kinds of photos that a folder rarely has."""


def calibration_photos(folder: Path) -> dict[str, UInt8[ndarray, "h w 3"]]:
    """The images to measure, by name: each photo plain and in one hard variant, then the first six in other shapes.

    The number in a name is the photo's place in the sorted folder. The committed ranges come from the nine photos that the
    task ``monoprior-marigold-v2-calibrate`` downloads.

    Raises:
        ValueError: If the folder has fewer photos than there are shapes.
    """
    images: list[Image.Image] = [Image.open(path).convert("RGB") for path in sorted(folder.iterdir())]
    if len(images) < len(CALIBRATION_SHAPES_WH):
        raise ValueError(f"{folder} has {len(images)} photos; the calibration needs at least {len(CALIBRATION_SHAPES_WH)}.")

    def resized(image: Image.Image, long_side: int) -> Image.Image:
        scale: float = long_side / max(image.size)
        return image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)

    photos: dict[str, UInt8[ndarray, "h w 3"]] = {}
    for index, image in enumerate(images):
        photos[f"plain{index}"] = np.array(resized(image, (1536, 1152, 768)[index % 3]))
        name: str = list(HARD_PHOTOS)[index % len(HARD_PHOTOS)]
        photos[f"{name}{index}"] = HARD_PHOTOS[name](np.array(resized(image, (1152, 768, 1536)[index % 3])))
    for image, (width, height) in zip(images, CALIBRATION_SHAPES_WH, strict=False):
        scale: float = min(image.width / width, image.height / height)
        crop: Image.Image = image.crop((0, 0, int(width * scale), int(height * scale)))
        photos[f"shape{width}x{height}"] = np.array(crop.resize((width, height), Image.Resampling.LANCZOS))
    return photos


def measure_ranges(model: MarigoldV2, photos: dict[str, UInt8[ndarray, "h w 3"]]) -> ActivationRanges:
    """Largest input of each linear layer and largest query, key and value of each block, over all outputs."""
    from diffusers.models.transformers import transformer_qwenimage

    inputs: dict[str, Tensor] = {}
    attention: dict[str, Tensor] = {}

    def keep(largest: dict[str, Tensor], name: str, values: Tensor) -> None:
        amax: Tensor = values.detach().abs().max().float()
        largest[name] = torch.maximum(largest[name], amax) if name in largest else amax

    blocks: torch.nn.ModuleList = model.transformer.transformer_blocks
    hooks: list[Any] = [
        module.register_forward_pre_hook(lambda _, args, name=name: keep(inputs, name, args[0]))
        for name, module in blocks.named_modules()
        if isinstance(module, AdaptedLinear)
    ]
    attend: Callable[..., Tensor] = transformer_qwenimage.dispatch_attention_fn
    calls: int = 0

    def measured(query: Tensor, key: Tensor, value: Tensor, **options: Any) -> Tensor:
        nonlocal calls
        for name, values in (("q", query), ("k", key), ("v", value)):
            keep(attention, f"{calls % len(blocks)}.attn.{name}", values)
        calls += 1
        return attend(query, key, value, **options)

    with patch.object(transformer_qwenimage, "dispatch_attention_fn", measured):
        for rgb in photos.values():
            model.predict_pixels(rgb, MARIGOLD_V2_OUTPUTS)
    for hook in hooks:
        hook.remove()
    return ActivationRanges({name: float(value) for name, value in inputs.items()}, {name: float(value) for name, value in attention.items()})
