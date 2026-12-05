"""GPU batch augmentation for the EgoHand RT-DETR fine-tune, on fixed hand slots.

A batch is ``pixels`` Float32[b, 3, h, w] RGB in [0, 1] (the whole frame resized, no letterbox), ``targets`` Float32[b, 2, 4] (per image
the normalised cxcywh box of slot 0, the wearer's left hand, and slot 1, the right hand; NaN where the hand is not a target) and
``visible`` Int64[b, 2] (``data.rtdetr_batches.DetectorImages``). Every transform works on the whole batch on the device, without a
host round trip.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float32, Int64
from serde import serde
from torch import Tensor
from torchvision.ops import box_convert


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class AugmentSettings:
    """Cheap batch augmentation; probabilities are per image."""

    flip_p: float = 0.5
    """Mirror the image; the hand slots swap (a mirrored left hand looks like a right hand)."""
    zoom_p: float = 0.5
    """Apply a random isotropic crop-in zoom (a crop resized back to the input). RECIPE.md: no zoom-out, edge hands are the target."""
    zoom_max: float = 1 / 0.6
    """Largest zoom factor: a crop of 0.6 of each side (RECIPE.md)."""
    min_box_px: float = 4.0
    """In a cropped image, boxes narrower or shorter than this many input pixels stop being targets."""
    min_area_kept: float = 0.25
    """In a cropped image, boxes with less than this share of their area inside the crop stop being targets."""
    photometric_p: float = 0.5
    brightness: float = 0.125
    """Factor range 1 +- this (upstream RandomPhotometricDistort, as are the three below)."""
    contrast: float = 0.5
    saturation: float = 0.5
    hue: float = 0.05
    """Hue rotation as a fraction of a full turn."""

    def __post_init__(self) -> None:
        if self.zoom_max < 1.0:
            raise ValueError(f"zoom_max {self.zoom_max} < 1: only crop-in zooms are supported")


def hflip(pixels: Float32[Tensor, "b 3 h w"], targets: Float32[Tensor, "b 2 4"], visible: Int64[Tensor, "b 2"], mask: Bool[Tensor, " b"]
          ) -> tuple[Float32[Tensor, "b 3 h w"], Float32[Tensor, "b 2 4"], Int64[Tensor, "b 2"]]:
    """Mirror the selected images: x -> 1 - x for the pixels and the box centres, and the two hand slots swap."""
    mirrored: Float32[Tensor, "b 2 4"] = targets.flip(1)
    mirrored = torch.cat([1.0 - mirrored[..., :1], mirrored[..., 1:]], dim=-1)
    return (torch.where(mask[:, None, None, None], pixels.flip(-1), pixels), torch.where(mask[:, None, None], mirrored, targets),
            torch.where(mask[:, None], visible.flip(1), visible))


def zoom(pixels: Float32[Tensor, "b 3 h w"], targets: Float32[Tensor, "b 2 4"], scale: Float32[Tensor, " b"], offset: Float32[Tensor, "b 2"],
         min_box_px: float, min_area_kept: float = 0.0) -> tuple[Float32[Tensor, "b 3 h w"], Float32[Tensor, "b 2 4"]]:
    """Isotropic crop-in by ``scale`` >= 1 about a corner offset: output point o shows input point ``o / scale + offset`` (``offset`` in
    normalised input coordinates, in [0, 1 - 1/scale]). Boxes follow and are clipped to the frame; in a cropped image a box stops being
    a target (NaN) when either side falls under ``min_box_px`` input pixels or less than ``min_area_kept`` of it stays inside. Images
    with scale 1 are not cropped and keep every box, whatever the rest of the batch drew."""
    height, width = pixels.shape[-2:]
    span: Float32[Tensor, " b"] = 1.0 / scale
    # affine_grid maps output [-1, 1] to input [-1, 1]: x_in = span * x_out + (span - 1 + 2 * offset).
    theta: Float32[Tensor, "b 2 3"] = torch.zeros(scale.shape[0], 2, 3, device=scale.device, dtype=torch.float32)
    theta[:, 0, 0] = span
    theta[:, 1, 1] = span
    theta[:, :, 2] = span[:, None] - 1.0 + 2.0 * offset
    grid: Float32[Tensor, "b h w 2"] = F.affine_grid(theta, list(pixels.shape), align_corners=False)
    cropped: Float32[Tensor, "b 3 h w"] = F.grid_sample(pixels - 0.5, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + 0.5
    corners: Float32[Tensor, "b 2 2 2"] = (box_convert(targets, "cxcywh", "xyxy").unflatten(-1, (2, 2)) - offset[:, None, None]) * scale[:, None, None, None]
    unclipped: Float32[Tensor, "b 2 4"] = corners.flatten(-2)
    moved: Float32[Tensor, "b 2 4"] = unclipped.clamp(0.0, 1.0)
    size: Float32[Tensor, "b 2 2"] = moved[..., 2:] - moved[..., :2]
    full: Float32[Tensor, "b 2"] = (unclipped[..., 2:] - unclipped[..., :2]).prod(-1).clamp(min=1e-12)
    keep: Bool[Tensor, "b 2"] = ((size[..., 0] * width >= min_box_px) & (size[..., 1] * height >= min_box_px) & (size.prod(-1) >= min_area_kept * full)
                                 | (scale == 1.0)[:, None])
    return cropped, torch.where(keep[..., None], box_convert(moved, "xyxy", "cxcywh"), torch.nan)


def photometric(pixels: Float32[Tensor, "b 3 h w"], settings: AugmentSettings, generator: torch.Generator) -> Float32[Tensor, "b 3 h w"]:
    """Per-image brightness, contrast, saturation and hue jitter (hue as a rotation about the grey axis), applied with photometric_p."""
    count: int = pixels.shape[0]
    device: torch.device = pixels.device

    def uniform(spread: float) -> Float32[Tensor, "b 1 1 1"]:
        return ((torch.rand(count, generator=generator, device=device) * 2 - 1) * spread).view(-1, 1, 1, 1)

    apply: Float32[Tensor, "b 1 1 1"] = (torch.rand(count, generator=generator, device=device) < settings.photometric_p).float().view(-1, 1, 1, 1)
    out: Float32[Tensor, "b 3 h w"] = pixels * (1.0 + uniform(settings.brightness) * apply)
    mean: Float32[Tensor, "b 1 1 1"] = out.mean(dim=(1, 2, 3), keepdim=True)
    out = (out - mean) * (1.0 + uniform(settings.contrast) * apply) + mean
    grey: Float32[Tensor, "b 1 h w"] = (0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3])
    out = (out - grey) * (1.0 + uniform(settings.saturation) * apply) + grey
    # Hue: rotate the chroma about the (1, 1, 1) axis (Rodrigues), angle per image.
    angle: Float32[Tensor, " b"] = (uniform(settings.hue) * apply).view(-1) * 2 * torch.pi
    cos: Float32[Tensor, " b"] = torch.cos(angle)
    sin: Float32[Tensor, " b"] = torch.sin(angle)
    third: float = 1.0 / 3.0
    root: float = third**0.5
    a: Float32[Tensor, " b"] = cos + (1 - cos) * third
    b: Float32[Tensor, " b"] = (1 - cos) * third - root * sin
    c: Float32[Tensor, " b"] = (1 - cos) * third + root * sin
    rotation: Float32[Tensor, "b 3 3"] = torch.stack([torch.stack([a, b, c], -1), torch.stack([c, a, b], -1), torch.stack([b, c, a], -1)], 1)
    out = torch.einsum("bij,bjhw->bihw", rotation, out)
    return out.clamp(0.0, 1.0)


def augment(pixels: Float32[Tensor, "b 3 h w"], targets: Float32[Tensor, "b 2 4"], visible: Int64[Tensor, "b 2"], settings: AugmentSettings,
            generator: torch.Generator) -> tuple[Float32[Tensor, "b 3 h w"], Float32[Tensor, "b 2 4"], Int64[Tensor, "b 2"]]:
    """Zoom, flip and photometric jitter with per-image random draws from ``generator`` (on the batch's device); a transform whose
    probability is 0 (the no-augmentation tail) does no work."""
    count: int = pixels.shape[0]
    device: torch.device = pixels.device
    if settings.zoom_p > 0.0:
        zoomed: Bool[Tensor, " b"] = torch.rand(count, generator=generator, device=device) < settings.zoom_p
        scale: Float32[Tensor, " b"] = torch.where(zoomed, torch.exp(torch.rand(count, generator=generator, device=device) * math.log(settings.zoom_max)), 1.0)
        offset: Float32[Tensor, "b 2"] = torch.rand(count, 2, generator=generator, device=device) * (1.0 - 1.0 / scale)[:, None]
        pixels, targets = zoom(pixels, targets, scale, offset, settings.min_box_px, settings.min_area_kept)
    pixels, targets, visible = hflip(pixels, targets, visible, torch.rand(count, generator=generator, device=device) < settings.flip_p)
    if settings.photometric_p > 0.0:
        pixels = photometric(pixels, settings, generator)
    return pixels, targets, visible
