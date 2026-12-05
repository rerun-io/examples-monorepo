"""GPU batch augmentation for the EgoHand RT-DETR fine-tune, on the shared batch contract.

The contract: ``pixel_values`` Float32[b, 3, 640, 640] RGB in [0, 1] (the whole frame resized, no letterbox); per image a
labels dict ``{"class_labels": Int64[n] (1 left, 2 right), "boxes": Float32[n, 4] normalized cxcywh}`` and the visible-keypoint
count of each box. Every transform works on the whole batch on the device, so the step stays GPU-bound.
"""
from dataclasses import dataclass
from typing import TypeAlias

import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float32, Int64
from serde import serde
from torch import Tensor

LEFT: int = 1
RIGHT: int = 2
"""EgoHand class ids, anatomical to the wearer."""

Labels: TypeAlias = dict[str, Tensor]
"""One image's HF RT-DETR target: ``class_labels`` Int64[n], ``boxes`` Float32[n, 4] normalized cxcywh."""


@dataclass(frozen=True, slots=True)
class DetectorBatch:
    """One training or validation batch in the shared contract."""

    pixel_values: Float32[Tensor, "b 3 h w"]
    """RGB in [0, 1], the full frame resized bilinearly to the net input."""
    labels: list[Labels]
    """Per image: ``class_labels`` (1 left, 2 right) and normalized cxcywh ``boxes``."""
    visible: list[Int64[Tensor, " n"]]
    """Per image: visible-keypoint count of each box (eval splits)."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class AugmentSettings:
    """Cheap batch augmentation; probabilities are per image."""

    enabled: bool = True
    flip_p: float = 0.5
    """Mirror the image; left and right swap classes."""
    zoom_p: float = 0.5
    """Apply a random isotropic zoom (in: a crop resized back; out: the frame shrinks onto a grey canvas)."""
    zoom_min: float = 1.0
    """Smallest zoom factor; below 1 zooms out. RECIPE.md: no zoom-out, egocentric hands at the frame edge are the target."""
    zoom_max: float = 1 / 0.6
    """Largest zoom factor: a crop of 0.6 of each side (RECIPE.md)."""
    min_box_px: float = 4.0
    """Boxes narrower or shorter than this many input pixels after the zoom are dropped."""
    min_area_kept: float = 0.25
    """Boxes with less than this share of their area inside the zoomed frame are dropped."""
    photometric_p: float = 0.5
    brightness: float = 0.125
    """Factor range 1 +- this (upstream RandomPhotometricDistort, as are the three below)."""
    contrast: float = 0.5
    saturation: float = 0.5
    hue: float = 0.05
    """Hue rotation as a fraction of a full turn."""

    def __post_init__(self) -> None:
        if not 0.0 < self.zoom_min <= 1.0 <= self.zoom_max:
            raise ValueError(f"zoom range must contain 1: [{self.zoom_min}, {self.zoom_max}]")


def hflip(batch: DetectorBatch, mask: Bool[Tensor, " b"]) -> DetectorBatch:
    """Mirror the selected images: x -> 1 - x for the pixels and the box centres, and class 1 <-> 2 (the hand side flips)."""
    flipped: Float32[Tensor, "b 3 h w"] = torch.where(mask[:, None, None, None], batch.pixel_values.flip(-1), batch.pixel_values)
    labels: list[Labels] = []
    for index, target in enumerate(batch.labels):
        if not bool(mask[index]):
            labels.append(target)
            continue
        boxes: Float32[Tensor, "n 4"] = target["boxes"].clone()
        boxes[:, 0] = 1.0 - boxes[:, 0]
        classes: Int64[Tensor, " n"] = target["class_labels"]
        swapped: Int64[Tensor, " n"] = torch.where(classes == LEFT, RIGHT, torch.where(classes == RIGHT, LEFT, classes))
        labels.append({"class_labels": swapped, "boxes": boxes})
    return DetectorBatch(flipped, labels, batch.visible)


def zoom(batch: DetectorBatch, scale: Float32[Tensor, " b"], offset: Float32[Tensor, "b 2"], min_box_px: float, min_area_kept: float = 0.0) -> DetectorBatch:
    """Isotropic zoom by ``scale`` about a corner offset: output point o shows input point ``o / scale + offset``.

    ``offset`` is in normalized input coordinates; scale > 1 crops (offset in [0, 1 - 1/scale]), scale < 1 shrinks the frame onto a
    0.5-grey canvas (offset in [1 - 1/scale, 0]). Boxes follow, are clipped to the frame, and are dropped (with their visible
    counts) when either side falls under ``min_box_px`` input pixels or less than ``min_area_kept`` of the box stays inside.
    """
    height: int = batch.pixel_values.shape[-2]
    width: int = batch.pixel_values.shape[-1]
    span: Float32[Tensor, " b"] = 1.0 / scale
    # affine_grid maps output [-1, 1] to input [-1, 1]: x_in = span * x_out + (span - 1 + 2 * offset).
    theta: Float32[Tensor, "b 2 3"] = torch.zeros(scale.shape[0], 2, 3, device=scale.device, dtype=torch.float32)
    theta[:, 0, 0] = span
    theta[:, 1, 1] = span
    theta[:, :, 2] = span[:, None] - 1.0 + 2.0 * offset
    grid: Float32[Tensor, "b h w 2"] = F.affine_grid(theta, list(batch.pixel_values.shape), align_corners=False)
    pixels: Float32[Tensor, "b 3 h w"] = F.grid_sample(batch.pixel_values - 0.5, grid, mode="bilinear", padding_mode="zeros", align_corners=False) + 0.5
    labels: list[Labels] = []
    visible: list[Int64[Tensor, " n"]] = []
    for index, target in enumerate(batch.labels):
        boxes: Float32[Tensor, "n 4"] = target["boxes"]
        xyxy: Float32[Tensor, "n 4"] = torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, :2] + boxes[:, 2:] / 2], dim=1)
        unclipped: Float32[Tensor, "n 4"] = ((xyxy.view(-1, 2, 2) - offset[index]) * scale[index]).view(-1, 4)
        moved: Float32[Tensor, "n 4"] = unclipped.clamp(0.0, 1.0)
        size: Float32[Tensor, "n 2"] = moved[:, 2:] - moved[:, :2]
        full: Float32[Tensor, " n"] = (unclipped[:, 2:] - unclipped[:, :2]).prod(-1).clamp(min=1e-12)
        keep: Bool[Tensor, " n"] = (size[:, 0] * width >= min_box_px) & (size[:, 1] * height >= min_box_px) & (size.prod(-1) >= min_area_kept * full)
        kept: Float32[Tensor, "k 4"] = moved[keep]
        labels.append({"class_labels": target["class_labels"][keep],
                       "boxes": torch.cat([(kept[:, :2] + kept[:, 2:]) / 2, kept[:, 2:] - kept[:, :2]], dim=1)})
        visible.append(batch.visible[index][keep])
    return DetectorBatch(pixels, labels, visible)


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


def augment(batch: DetectorBatch, settings: AugmentSettings, generator: torch.Generator) -> DetectorBatch:
    """Zoom, flip and photometric jitter with per-image random draws from ``generator`` (on the batch's device)."""
    if not settings.enabled:
        return batch
    count: int = batch.pixel_values.shape[0]
    device: torch.device = batch.pixel_values.device
    zoomed: Bool[Tensor, " b"] = torch.rand(count, generator=generator, device=device) < settings.zoom_p
    log_scale: Float32[Tensor, " b"] = torch.rand(count, generator=generator, device=device) * (
        torch.log(torch.tensor(settings.zoom_max)) - torch.log(torch.tensor(settings.zoom_min))).item() + torch.log(torch.tensor(settings.zoom_min)).item()
    scale: Float32[Tensor, " b"] = torch.where(zoomed, torch.exp(log_scale), torch.ones_like(log_scale))
    offset: Float32[Tensor, "b 2"] = torch.rand(count, 2, generator=generator, device=device) * (1.0 - 1.0 / scale)[:, None]
    if bool(zoomed.any()):
        batch = zoom(batch, scale, offset, settings.min_box_px, settings.min_area_kept)
    batch = hflip(batch, torch.rand(count, generator=generator, device=device) < settings.flip_p)
    return DetectorBatch(photometric(batch.pixel_values, settings, generator), batch.labels, batch.visible)
