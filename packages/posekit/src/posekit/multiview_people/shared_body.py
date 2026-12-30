"""Find two ids that lie on one body in one camera, from the mask boxes of all cameras.

Two people in contact also have boxes that coincide in one camera. The other cameras tell the two cases apart: real people
have masks there, while an id that slid onto somebody else's body is held by one other camera or by none.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import TypeAlias

import numpy as np
from jaxtyping import Float32
from numpy import ndarray

from posekit.multiview_people.rig_identity import box_overlap

FrameBoxes: TypeAlias = Sequence[Mapping[int, Float32[ndarray, "4"]]]
"""One frame: per camera, person id -> mask box."""
SHARED_IOU: float = 0.5
"""Two mask boxes that overlap this much can show one body."""
MIN_FRAMES: int = 10
"""Frames two ids must share a body: somebody who walks past a figure shares its place for less."""
MAX_GAP: int = 12
"""Frames without a shared box inside one stretch; ids on one body flicker."""
SAME_PERSON: float = 0.5
"""An id of one camera is a person when it shares that person's body for more than this part of its life."""
STEADY: float = 0.8
"""Part of a stretch in which the boxes must coincide before anything is changed; two people move apart in between."""


@dataclass(frozen=True, slots=True)
class SharedBody:
    """Two ids on one body in one camera."""

    camera: int
    """Camera index."""
    person: int
    """The id that more cameras hold, else the older one."""
    extra: int
    """The id that does not belong there."""
    first: int
    """First frame, counted from the start of the run."""
    last: int
    """Last frame."""
    frames: int = 0
    """Frames of the stretch in which the two boxes coincide."""


def find_shared_bodies(frames: Sequence[FrameBoxes]) -> list[SharedBody]:
    """Find the stretches in which an id lies on a body that has another id.

    Args:
        frames: Mask boxes per frame and camera.

    Returns:
        The stretches, by first frame. None for fewer than three cameras: nothing tells contact and one body apart there.
    """
    if not frames or len(frames[0]) < 3:
        return []
    shared: dict[tuple[int, int, int], list[tuple[int, int, int]]] = defaultdict(list)
    for frame, cameras in enumerate(frames):
        for camera, boxes in enumerate(cameras):
            for a, b in combinations(sorted(boxes), 2):
                if box_overlap(boxes[a], boxes[b]).iou >= SHARED_IOU:
                    others: list[Mapping[int, Float32[ndarray, "4"]]] = [views for c, views in enumerate(cameras) if c != camera]
                    shared[camera, a, b].append((frame, sum(a in views for views in others), sum(b in views for views in others)))
    found: list[SharedBody] = []
    for (camera, a, b), rows in shared.items():
        breaks: list[int] = [i for i in range(1, len(rows)) if rows[i][0] - rows[i - 1][0] > MAX_GAP]
        for start, stop in zip([0, *breaks], [*breaks, len(rows)], strict=True):
            stretch: list[tuple[int, int, int]] = rows[start:stop]
            held_a, held_b = (float(np.mean([row[k] for row in stretch])) for k in (1, 2))
            # Fewer than two other cameras on average: one ray crosses many bodies, two fix a place.
            if len(stretch) < MIN_FRAMES or min(held_a, held_b) >= 1.5:
                continue
            person, extra = (b, a) if held_b > held_a else (a, b)
            found.append(SharedBody(camera=camera, person=person, extra=extra, first=stretch[0][0], last=stretch[-1][0], frames=len(stretch)))
    return sorted(found, key=lambda s: (s.first, s.camera, s.extra))


@dataclass(slots=True)
class Repairs:
    """What to do about ids that share a body."""

    joined: dict[int, int] = field(default_factory=dict)
    """Ids that are another person all their life: ``{extra id: person id}``."""
    moved: list[SharedBody] = field(default_factory=list)
    """Stretches in which the extra id's pixels belong to the person."""
    open: list[SharedBody] = field(default_factory=list)
    """Stretches that boxes alone cannot decide: somebody has to look."""


def plan_repairs(frames: Sequence[FrameBoxes]) -> Repairs:
    """Decide what the shared bodies of a clip mean.

    An id that three cameras once held at the same time is a real person and is never changed: people in contact can hide
    each other from most cameras. Of the others, the id gives way to a person whom three cameras held.

    Args:
        frames: Mask boxes per frame and camera.

    Returns:
        The repairs; ids that need none do not appear.
    """
    held: dict[int, int] = defaultdict(int)
    views: dict[int, set[int]] = defaultdict(set)
    life: dict[int, int] = defaultdict(int)
    for cameras in frames:
        for i in {i for boxes in cameras for i in boxes}:
            holders: list[int] = [camera for camera, boxes in enumerate(cameras) if i in boxes]
            held[i], life[i] = max(held[i], len(holders)), life[i] + 1
            views[i].update(holders)
    repairs = Repairs()
    for s in find_shared_bodies(frames):
        if held[s.extra] >= 3 or held[s.person] < 3 or s.frames < STEADY * (s.last - s.first + 1):
            repairs.open.append(s)
        elif len(views[s.extra]) == 1 and s.frames > SAME_PERSON * life[s.extra]:
            repairs.joined[s.extra] = s.person
        else:
            repairs.moved.append(s)
    repairs.moved = [s for s in repairs.moved if s.extra not in repairs.joined]
    return repairs
