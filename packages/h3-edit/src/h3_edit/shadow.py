"""The shadow that a person throws on the ground, for a camera that moves (experimental).

SAM 3 finds shadows by a text prompt, those of trees and buildings too. A person's own shadow starts at the feet and points the
same way through the whole clip. This works for a hard shadow. A soft one, as under a grey sky, SAM 3 does not find, and one on
a wall does not touch the feet; both stay.
"""

from typing import NamedTuple

import numpy as np
import torch
from jaxtyping import Bool, Float64, Int64, UInt8
from numpy import ndarray
from sam3.api.predictor import SAM3Config, SAM3Predictor
from scipy import ndimage
from torch import Tensor

from h3_edit.models import OnStage, gpu_turn
from h3_edit.video import resized

PROMPT: str = "shadow"
WIDTH: int = 864
"""SAM 3 and the choice work on a picture this wide."""
TURN: int = 300
"""Frames per turn on a shared GPU: about a minute."""
BODY: float = 0.2
"""A piece of the mask smaller than this part of the largest one is no body, but a ball or a racket."""
FEET: float = 0.15
"""The lowest part of a body, in body heights."""
NEAR: float = 0.12
"""A shadow starts at most this far from the feet, in body heights."""
SHOES: float = 0.06
"""How far around the feet the ground is drawn again, in body heights: there the shoes keep the light away."""
TURNED: float = 0.7
"""The direction of a shadow, seen from the feet, may differ this much from the clip's usual one, in radians."""
WHOLE: float = 0.6
"""A shadow smaller than this part of its neighbours' is only a piece."""
NEIGHBOURS: int = 5
"""Frames before and after that say how large a shadow is."""


class Ground(NamedTuple):
    """The ground to draw again."""

    mask: Bool[ndarray, "n h w"]
    """The person's own shadows, and what is right at the shoes."""
    frames: int
    """In how many frames there is a shadow."""


class Body(NamedTuple):
    """One person in one frame."""

    area: int
    """In pixels."""
    height: int
    """In pixels."""
    feet: Bool[ndarray, "h w"]
    """The lowest part."""
    distance: Float64[ndarray, "h w"]
    """How far every pixel is from the feet."""


def _bodies(mask: Bool[ndarray, "h w"]) -> list[Body]:
    """The connected pieces that can be a person."""
    labels, count = ndimage.label(mask)
    areas: Int64[ndarray, "k"] = np.bincount(labels.ravel())[1:]
    bodies: list[Body] = []
    for index in range(count):
        if areas[index] < BODY * areas.max():
            continue
        feet: Bool[ndarray, "h w"] = labels == index + 1
        rows: Int64[ndarray, "r"] = np.flatnonzero(feet.any(axis=1))
        height: int = int(rows[-1] - rows[0]) + 1
        feet[: int(rows[-1] + 1 - FEET * height)] = False
        bodies.append(Body(int(areas[index]), height, feet, np.asarray(ndimage.distance_transform_edt(~feet), dtype=np.float64)))
    return bodies


def _apart(one: Float64[ndarray, "k"], other: float) -> Float64[ndarray, "k"]:
    """The angle between directions."""
    return np.abs(np.angle(np.exp(1j * (one - other))))


def own_shadows(
    person: Bool[ndarray, "n h w"], others: Bool[ndarray, "n h w"], found: list[list[Bool[ndarray, "h w"]]]
) -> Ground:
    """Choose the shadows that belong to a person.

    Args:
        person: The mask of whom to remove; may hold several people.
        others: The mask of the people who stay; a shadow that is nearer to their feet is theirs.
        found: All shadows of every frame.
    """
    pieces: list[list[tuple[ndarray, float]]] = []  # per frame: what starts at the feet, and its direction from there
    places: list[ndarray | None] = []
    counts: list[int] = []  # people to remove
    theirs: Bool[ndarray, "n h w"] = np.zeros_like(person)  # nearer to the feet of a person who stays
    shoes: Bool[ndarray, "n h w"] = np.zeros_like(person)
    for index, shadows in enumerate(found):
        here: list[tuple[ndarray, float]] = []
        bodies: list[Body] = _bodies(person[index])
        places.append(np.array(ndimage.center_of_mass(np.logical_or.reduce([body.feet for body in bodies]))) if bodies else None)
        counts.append(len(bodies))
        for body in bodies:
            shoes[index] |= body.distance <= max(1, round(SHOES * body.height))
        nobody: ndarray = np.full(person.shape[1:], np.inf)
        kept: ndarray = np.minimum.reduce([nobody, *(body.distance for body in _bodies(others[index]))])
        theirs[index] = kept < np.minimum.reduce([nobody, *(body.distance for body in bodies)])
        for shadow in shadows if bodies else []:
            labels, count = ndimage.label(ndimage.binary_dilation(shadow, iterations=2))
            for label in range(1, count + 1):
                piece: Bool[ndarray, "h w"] = shadow & (labels == label)
                gap, owner = min(((float(body.distance[piece].min()), body) for body in bodies), key=lambda pair: pair[0])
                if gap < NEAR * owner.height and gap <= kept[piece].min() and piece.sum() <= owner.area:
                    down, right = np.array(ndimage.center_of_mass(piece)) - np.array(ndimage.center_of_mass(owner.feet))
                    here.append((piece, float(np.arctan2(down, right))))
        pieces.append(here)
    mine: Bool[ndarray, "n h w"] = np.zeros_like(person)
    angles: Float64[ndarray, "k"] = np.array([angle for here in pieces for _, angle in here], dtype=np.float64)
    if len(angles):
        usual: float = float(angles[np.argmax([(_apart(angles, angle) < TURNED / 2).sum() for angle in angles])])
        for index, here in enumerate(pieces):
            for piece, angle in here:
                if _apart(np.array([angle]), usual)[0] < TURNED:
                    mine[index] |= piece
        _fill_gaps(mine, places, counts, theirs)
    return Ground(mine | shoes, int((mine & ~shoes).any(axis=(1, 2)).sum()))


def _fill_gaps(mine: Bool[ndarray, "n h w"], places: list[ndarray | None], counts: list[int], theirs: Bool[ndarray, "n h w"]) -> None:
    """Where the shadow is missing, or only a piece of it was found: the ones of the nearest frames, moved with the feet.

    Only frames with as many people help: when one leaves, the middle of the feet jumps. What is ``theirs`` stays.
    """
    size: Float64[ndarray, "n"] = mine.sum(axis=(1, 2)).astype(np.float64)
    usual: list[float] = [float(np.median(size[max(0, index - NEIGHBOURS) : index + NEIGHBOURS + 1])) for index in range(len(mine))]
    gaps: list[int] = [index for index in range(len(mine)) if places[index] is not None and size[index] < WHOLE * usual[index]]
    good: list[int] = [index for index in range(len(mine)) if size[index] > 0 and index not in gaps]
    for index in gaps:
        alike: list[int] = [other for other in good if counts[other] == counts[index]]
        for source in [other for other in alike if other < index][-1:] + [other for other in alike if other > index][:1]:
            here, there = places[index], places[source]
            assert here is not None and there is not None
            down, right = np.round(here - there).astype(int).tolist()
            mine[index] |= ndimage.shift(mine[source].astype(np.uint8), (down, right), order=0).astype(bool) & ~theirs[index]


def find_shadows(video: UInt8[Tensor, "n 3 h w"], on_stage: OnStage) -> list[list[Bool[ndarray, "h w"]]]:
    """All shadows that SAM 3 sees in every frame. It leaves the GPU, and the RAM, before H3 comes."""
    found: list[list[Bool[ndarray, "h w"]]] = []
    sam: SAM3Predictor | None = None
    for part in video.split(TURN):
        with gpu_turn(on_stage):
            if sam is None:
                sam = SAM3Predictor(SAM3Config())
            model: torch.nn.Module = sam.sam3_model
            model.to("cuda")
            found += [list(sam.predict_single_image(frame.permute(1, 2, 0).contiguous().numpy(), PROMPT).masks > 0.5) for frame in part]
            model.to("cpu")
        on_stage(f"Looking for the shadow: {len(found)} of {len(video)} frames")
    return found


def with_shadow(
    video: UInt8[Tensor, "n 3 h w"], person: Bool[Tensor, "n h w"], others: Bool[Tensor, "n h w"], on_stage: OnStage
) -> Bool[Tensor, "n h w"]:
    """The mask of a person together with their shadow on the ground."""
    height, width = video.shape[2:]
    size: tuple[int, int] = (height, width) if width <= WIDTH else (round(height * WIDTH / width), WIDTH)
    small: list[ndarray] = [torch.nn.functional.interpolate(mask[:, None].float(), size, mode="area")[:, 0].gt(0.5).numpy() for mask in (person, others)]
    found: list[list[Bool[ndarray, "h w"]]] = find_shadows(resized(video, *size, torch.device("cpu")), on_stage)
    ground: Ground = own_shadows(small[0], small[1], found)
    on_stage(f"The shadow is known in {ground.frames} of {len(video)} frames" + ("; a soft shadow is not found and stays" if 2 * ground.frames < len(video) else ""))
    parts: list[Tensor] = [
        torch.nn.functional.interpolate(part[:, None].float(), (height, width), mode="nearest")[:, 0] > 0 for part in torch.from_numpy(ground.mask).split(17)
    ]
    return torch.cat(parts) | person
