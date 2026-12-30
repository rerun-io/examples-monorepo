"""The clean plate: what a fixed camera saw of a place while no person hid it.

Where the plate has a pixel, it is real, still, and costs no GPU time. H3 is needed only for what was never seen, and for a
camera that moves.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Bool, Float, Float32, UInt8
from numpy import ndarray
from scipy import fft, ndimage
from torch import Tensor

from h3_edit.remove import GROW, MAX_TONE, fill_holes, grown

MOST: int = 150
"""Frames that the median uses at most, spread over the video."""
FEWEST: int = 5
"""A pixel that fewer of these frames show counts as never seen."""
SPECK: float = 0.002
"""Share of the picture up to which a place that was never seen is closed from its surroundings."""
ROWS: int = 32
"""Picture rows per step, for the memory."""
SHADOW_WIDTH: int = 864
"""A shadow is soft: a larger picture is made this wide to find it."""
HOLD: float = 2e-4
"""How strongly the plate keeps the median's level: over about 70 pixels (1 / sqrt)."""
SOFT: float = 8.0
"""Added to the grey levels before the logarithm, against noise in the dark."""
REACH: float = 0.15
"""How far from the person a shadow is looked for, in widths of the picture."""
LIT, DARK = 0.985, 0.95
"""Brightness against the plate: at the first no shadow, at the second a full one."""
HANDOVER: float = 0.03
"""Between two people a shadow passes from one to the other over this distance, in widths of the picture."""
SAME_COLOUR: float = 0.08
"""Largest difference between the channels' brightness that a light shadow has; at twice this it is another thing."""
DEEPER: float = 0.25
"""What a deep shadow adds to it, per lost brightness: there the light comes from other sides."""
SAME_DETAIL: float = 0.7
"""Correlation of the fine detail of plate and frame from which the camera stands still. 14 real clips: 0.91 and more, or 0.46 and less."""


@dataclass(frozen=True, slots=True)
class Plate:
    """The scene without the person."""

    picture: UInt8[Tensor, "3 h w"]
    """The median of the frames that show each pixel."""
    seen: Bool[Tensor, "h w"]
    """Where the person was away for long enough, or only a speck is missing."""


def _median(video: UInt8[Tensor, "k 3 h w"], away: Bool[Tensor, "k h w"]) -> Plate:
    rows: list[Tensor] = []
    for top in range(0, video.shape[2], ROWS):
        part: Float32[Tensor, "k 3 rows w"] = video[:, :, top : top + ROWS].float()
        rows.append(part.masked_fill(~away[:, None, top : top + ROWS], math.nan).nanmedian(dim=0).values)
    return Plate(torch.cat(rows, dim=1).nan_to_num(0).byte(), away.sum(dim=0) >= FEWEST)


def _brighter(video: UInt8[Tensor, "k 3 h w"], away: Bool[Tensor, "k h w"]) -> Plate:
    """The brightest quarter instead of the middle: a place that lies in the shadow for most of the time counts as lit."""
    rows: list[Tensor] = []
    for top in range(0, video.shape[2], ROWS):
        part: Float32[Tensor, "k 3 rows w"] = video[:, :, top : top + ROWS].float()
        rows.append(part.masked_fill(~away[:, None, top : top + ROWS], math.nan).nanquantile(0.85, dim=0))
    return Plate(torch.cat(rows, dim=1).nan_to_num(0).byte(), away.sum(dim=0) >= FEWEST)


def clean_plate(video: UInt8[Tensor, "n 3 h w"], person: Bool[Tensor, "n h w"], margin: int = 12) -> Plate:
    """The median over the frames in which the person is at least ``margin`` pixels away and casts no shadow.

    A first, bright plate finds the shadows; a place that is never without one keeps it.
    """
    chosen: Tensor = torch.linspace(0, len(video) - 1, min(len(video), MOST)).round().long()
    frames, people = video[chosen], person[chosen]
    away: Bool[Tensor, "k h w"] = ~grown(people, margin)
    lit: Bool[Tensor, "k h w"] = away & (shadow_of(frames, _brighter(frames, away), people) < 0.2)
    first, second = _median(frames, away), _median(frames, lit)
    level: UInt8[Tensor, "3 h w"] = torch.where(second.seen, second.picture, first.picture)
    # The solved plate passes smoothly over places that nobody saw; for small ones that is good enough, and saves a model.
    labels, count = ndimage.label(~first.seen.numpy())
    small: Bool[Tensor, "h w"] = torch.from_numpy(np.bincount(labels.ravel(), minlength=count + 1)[labels] <= SPECK * labels.size)
    return Plate(_without_steps(frames, away, lit, level, first.seen), first.seen | small)


def _slope(video: Float[Tensor, "k 3 h w"], away: Bool[Tensor, "k h w"], lit: Bool[Tensor, "k h w"], dim: int) -> Float[Tensor, "3 h w"]:
    """The median step to the next pixel over the frames that show both; 0 where none does, and at the last pixel."""
    size: int = video.shape[dim]
    step: Float[Tensor, "k 3 h2 w2"] = video.narrow(dim, 1, size - 1) - video.narrow(dim, 0, size - 1)
    medians: list[Tensor] = []
    for good in (lit, away):
        both: Tensor = good.narrow(dim - 1, 1, size - 1) & good.narrow(dim - 1, 0, size - 1)
        medians.append(step.masked_fill(~both[:, None], math.nan).nanmedian(dim=0).values)
    slope: Float[Tensor, "3 h2 w2"] = torch.where(medians[0].isnan(), medians[1], medians[0]).nan_to_num(0)
    return torch.nn.functional.pad(slope, (0, 1) if dim == 3 else (0, 0, 0, 1))


def _without_steps(
    frames: UInt8[Tensor, "k 3 h w"], away: Bool[Tensor, "k h w"], lit: Bool[Tensor, "k h w"], level: UInt8[Tensor, "3 h w"], seen: Bool[Tensor, "h w"]
) -> UInt8[Tensor, "3 h w"]:
    """The plate from the median of the slopes.

    Neighbours in the plain median come from different frames, with a little more or less shadow, and that draws outlines. A
    slope compares two pixels of one frame, and a shadow that moves drops out of its median (Weiss, "Deriving intrinsic images
    from image sequences"). The Poisson equation turns the slopes into a picture; ``level`` holds it over long distances only.
    """
    height, width = seen.shape
    logs: Float[Tensor, "k 3 h w"] = (frames.float() + SOFT).log()
    down: Float[Tensor, "3 h w"] = torch.cat([_slope(logs[:, :, top : top + ROWS + 1], away[:, top : top + ROWS + 1], lit[:, top : top + ROWS + 1], 2)[:, :ROWS] for top in range(0, height, ROWS)], dim=1)[:, :height]
    right: Float[Tensor, "3 h w"] = torch.cat([_slope(logs[:, :, top : top + ROWS], away[:, top : top + ROWS], lit[:, top : top + ROWS], 3) for top in range(0, height, ROWS)], dim=1)
    whole: Float[Tensor, "3 h w"] = fill_holes((level.float() + SOFT).log()[None], seen[None, None].float())[0]
    divergence: Float[Tensor, "3 h w"] = right - torch.nn.functional.pad(right, (1, 0))[:, :, :-1] + down - torch.nn.functional.pad(down, (0, 0, 1, 0))[:, :-1]
    waves: ndarray = 4 - 2 * np.cos(np.pi * np.arange(height) / height)[:, None] - 2 * np.cos(np.pi * np.arange(width) / width)[None]
    solved: ndarray = fft.idctn(fft.dctn((HOLD * whole - divergence).double().numpy(), axes=(1, 2), norm="ortho") / (waves + HOLD), axes=(1, 2), norm="ortho")
    return (torch.from_numpy(solved).exp() - SOFT).clamp(0, 255).round().byte()


def _exposure(frame: Float[Tensor, "3 h w"], plate: Plate, person: Bool[Tensor, "h w"]) -> Float[Tensor, "3 h w"]:
    """The plate in the light of one frame: cameras change their exposure."""
    picture: Float[Tensor, "3 h w"] = plate.picture.float() / 255
    fair: Bool[Tensor, "h w"] = ~person & plate.seen & (picture.amin(dim=0) > 0.08) & (frame.amax(dim=0) < 0.98)
    if int(fair.sum()) < 100:
        return picture
    gain: Float[Tensor, "3"] = (frame[:, fair] / picture[:, fair]).median(dim=1).values
    return picture * gain[:, None, None]


def _blur(values: Float[Tensor, "c h w"], weight: Float[Tensor, "h w"], pixels: int) -> Float[Tensor, "c h w"]:
    """The mean of a square around each pixel, of the places with a weight."""
    size: int = 2 * pixels + 1
    total: Tensor = torch.nn.functional.avg_pool2d((values * weight)[None], size, 1, pixels, count_include_pad=False)[0]
    return total / torch.nn.functional.avg_pool2d(weight[None, None], size, 1, pixels, count_include_pad=False)[0].clamp_min(1e-6)


def _shadow(
    frame: Float[Tensor, "3 h w"], lit: Float[Tensor, "3 h w"], seen: Bool[Tensor, "h w"], person: Bool[Tensor, "h w"], keep: Bool[Tensor, "h w"]
) -> Float[Tensor, "h w"]:
    height, width = person.shape
    if width > SHADOW_WIDTH:
        small: tuple[int, int] = (round(height * SHADOW_WIDTH / width), SHADOW_WIDTH)
        pictures: Tensor = torch.nn.functional.interpolate(torch.stack([frame, lit]), small, mode="area")
        flags: Tensor = torch.nn.functional.adaptive_max_pool2d(torch.stack([~seen, person, keep])[None].float(), small)[0] > 0
        found: Tensor = _shadow(pictures[0], pictures[1], ~flags[0], flags[1], flags[2])
        return torch.nn.functional.interpolate(found[None, None], (height, width), mode="bilinear")[0, 0] * seen
    around: Bool[Tensor, "h w"] = ~grown((person | keep)[None], 1)[0]
    ratio: Float[Tensor, "3 h w"] = (_blur(frame, around.float(), 2) + 0.02) / (_blur(lit, around.float(), 2) + 0.02)
    light: Float[Tensor, "h w"] = ratio.mean(dim=0)
    colour: Float[Tensor, "h w"] = (ratio / light - 1).abs().amax(dim=0)
    strength: Float[Tensor, "h w"] = ((LIT - light) / (LIT - DARK)).clamp(0, 1) * (2 - colour / (SAME_COLOUR + DEEPER * (1 - light).clamp(0, 1))).clamp(0, 1)
    near: Bool[Tensor, "h w"] = grown(person[None], round(REACH * frame.shape[2]))[0]
    strength = strength * (near & around & seen)
    # Without the thin rims of other things; but a thin strip that touches the person, as between two feet, is a shadow.
    core: Tensor = -torch.nn.functional.max_pool2d(-strength.masked_fill(~around, 1.0)[None, None], 5, 1, 2) * around
    wide: Tensor = torch.nn.functional.max_pool2d(core, 11, 1, 5)
    soft: Float[Tensor, "h w"] = torch.nn.functional.avg_pool2d(wide, 5, 1, 2)[0, 0]
    if not keep.any():
        return soft
    to_keep, to_person = (np.asarray(ndimage.distance_transform_edt(~mask.numpy())) for mask in (keep, person))
    return soft * torch.from_numpy((to_keep - to_person) / (HANDOVER * width)).float().clamp(0, 1)  # each shadow belongs to the nearest person


def shadow_of(video: UInt8[Tensor, "n 3 h w"], plate: Plate, person: Bool[Tensor, "n h w"]) -> Float[Tensor, "n h w"]:
    """How much of a shadow each pixel near the person has: darker than the plate, in the same colour; with soft edges."""
    layers: list[Tensor] = []
    for frame, hole in zip(video, person, strict=True):
        picture: Float[Tensor, "3 h w"] = frame.float() / 255
        layers.append(_shadow(picture, _exposure(picture, plate, hole), plate.seen, hole, torch.zeros_like(hole)) if hole.any() else torch.zeros(hole.shape))
    return torch.stack(layers)


def fill_from_plate(
    video: UInt8[Tensor, "n 3 h w"],
    person: Bool[Tensor, "n h w"],
    plate: Plate,
    keep: Bool[Tensor, "n h w"] | None = None,
    shadows: bool = True,
) -> tuple[UInt8[Tensor, "n 3 h w"], Bool[Tensor, "n h w"]]:
    """Put the plate where the person and the shadow are, in the light of each frame.

    Args:
        video: The frames.
        person: The mask as it came; it grows here as in :func:`h3_edit.remove.remove_person`.
        plate: From :func:`clean_plate`.
        keep: Other people, whose pixels stay.
        shadows: Whether the shadow goes too.

    Returns:
        The frames, and what is left for H3: parts of the hole that no frame shows.
    """
    stay: Bool[Tensor, "n h w"] = torch.zeros_like(person) if keep is None else keep
    holes: Bool[Tensor, "n h w"] = grown(person, GROW) & ~stay
    filled: list[Tensor] = []
    for frame, hole, others in zip(video, holes, stay, strict=True):
        if not hole.any():
            filled.append(frame)
            continue
        picture: Float[Tensor, "3 h w"] = frame.float() / 255
        lit: Float[Tensor, "3 h w"] = _exposure(picture, plate, hole | others)
        alpha: Float[Tensor, "h w"] = _shadow(picture, lit, plate.seen, hole, others) if shadows else torch.zeros(hole.shape)
        alpha = torch.where(hole, 1.0, alpha) * (plate.seen & ~others)
        error: Float[Tensor, "3 h w"] = picture - lit
        valid: Tensor = ~hole & ~others & (alpha < 0.01) & plate.seen & (error.abs().amax(dim=0) < MAX_TONE)
        local: Float[Tensor, "3 h w"] = fill_holes(error[None], valid[None, None].float())[0]  # the light around the hole
        mixed: Float[Tensor, "3 h w"] = picture + alpha * (lit + local - picture)
        filled.append(torch.where(alpha > 0, (mixed.clamp(0, 1) * 255).round().byte(), frame))
    return torch.stack(filled), holes & ~plate.seen


def _fine(picture: UInt8[Tensor, "3 h w"]) -> Float[Tensor, "h w"]:
    """The grey picture less its blur."""
    grey: Float[Tensor, "1 1 h w"] = picture.float().mean(dim=0)[None, None]
    return (grey - torch.nn.functional.avg_pool2d(torch.nn.functional.pad(grey, (2, 2, 2, 2), mode="replicate"), 5, 1))[0, 0]


def is_fixed(video: UInt8[Tensor, "n 3 h w"], person: Bool[Tensor, "n h w"]) -> bool:
    """Whether the camera stands still: the median of the frames then shows the fine detail of each of them, else it is a blur.

    A clip that is too dark or too noisy to tell counts as moving, where H3 draws and nothing relies on the plate.
    """
    chosen: list[int] = torch.linspace(0, len(video) - 1, min(len(video), 12)).round().long().tolist()
    plate: Plate = _median(video[chosen], ~grown(person[chosen], GROW))
    of_plate: Float[Tensor, "h w"] = _fine(plate.picture)
    most: float = 3 * float(of_plate[plate.seen].abs().mean()) if plate.seen.any() else 0.0  # so that the edge of a shadow does not outweigh the scene
    likeness: list[float] = []
    for index in chosen:
        fair: Bool[Tensor, "h w"] = ~grown(person[index : index + 1], GROW)[0] & plate.seen
        ours, theirs = of_plate[fair].clamp(-most, most), _fine(video[index])[fair].clamp(-most, most)
        likeness.append(float(ours @ theirs / (ours.norm() * theirs.norm()).clamp_min(1e-6)))
    return sorted(likeness)[len(likeness) // 2] > SAME_DETAIL
