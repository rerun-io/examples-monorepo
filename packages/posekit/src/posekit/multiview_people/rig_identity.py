"""One id per person over a whole camera rig: the decisions of one detection tick, without any model or GPU.

A detection continues a person for three reasons, scored together per camera and solved one-to-one:

- place: the person's 3D position (where the masks of all cameras meet) lies in the detection's ray fan;
- mask: the detection covers the box of the person's live mask in that camera;
- look: its appearance vector is close to the person's gallery.

While people touch, their places are equal and the mask decides. Once they part, the place outweighs a mask that slid
onto the other person in one camera, because the other cameras hold the position: that camera's masks are put right.
Detections that fit nobody are grouped over the cameras into new people; no camera is a reference. With one camera there
are no positions, so mask and look decide.
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.optimize import linear_sum_assignment

from posekit.multiview_people.rays import RayFan, RayGroup, fan_distance_m, group_rays, meeting_point


@dataclass(frozen=True, slots=True)
class RigIdentityConfig:
    """Weights and gates of the identity decisions (metres and frames)."""

    place_weight: float = 0.5
    """Weight of the place score."""
    mask_weight: float = 0.35
    """Weight of the live-mask score; below ``place_weight``, so a mask on the wrong person loses once people part."""
    look_weight: float = 0.15
    """Weight of the appearance score."""
    place_sigma_m: float = 0.25
    """Distance at which the place score falls to 0.61."""
    place_gate_m: float = 0.6
    """A detection farther than this from a person's position is not that person."""
    speed_m_per_frame: float = 0.05
    """The gate grows by this per frame since the position was last measured (1.5 m/s at 30 fps)."""
    stale_frames: int = 60
    """A position this old says nothing any more: only the look can bring the person back."""
    return_look: float = 0.75
    """Cosine similarity a returning person needs."""
    return_margin: float = 0.03
    """How much better the returning person must fit than any other person."""
    group_distance_m: float = 0.35
    """Largest distance of a detection's fan to a new person's position."""
    min_mask_cover: float = 0.5
    """A detection continues a live mask when it covers this fraction of the mask's box."""
    confirm_ticks: int = 2
    """Detection ticks in a row before a person that only one camera of a rig sees gets an id."""
    gallery_size: int = 32
    """Appearance vectors kept per person."""


@dataclass(frozen=True, slots=True)
class Sighting:
    """One detected person in one camera."""

    camera: int
    """Camera index."""
    box_xyxy: Float32[ndarray, "4"]
    """Box in the camera's pixels."""
    score: float
    """Detector confidence."""
    fan: RayFan | None
    """World rays through the box; None for a camera without calibration."""
    appearance: Float32[ndarray, "d"]
    """Unit appearance vector."""


@dataclass(slots=True)
class Person:
    """What is known about one person."""

    position: Float64[ndarray, "3"] | None
    """Last measured 3D centre; None while only one camera has seen the person."""
    position_tick: int
    """Frame of ``position``."""
    gallery: deque[Float32[ndarray, "d"]]
    """Recent appearance vectors."""


@dataclass(slots=True)
class IdentityPlan:
    """What one detection tick decides."""

    assigned: dict[int, int] = field(default_factory=dict)
    """Sighting row -> person id."""
    restart: set[tuple[int, int]] = field(default_factory=set)
    """``(camera, person id)`` whose mask memory is of someone else: forget it before the new prompt."""
    joined: dict[int, int] = field(default_factory=dict)
    """Ids that turned out to be another, older person: ``{later id: first id}``."""


def covered_fraction(box: Float32[ndarray, "4"], by: Float32[ndarray, "4"]) -> float:
    """Fraction of ``box``'s area inside ``by``."""
    width: float = max(0.0, min(float(box[2]), float(by[2])) - max(float(box[0]), float(by[0])))
    height: float = max(0.0, min(float(box[3]), float(by[3])) - max(float(box[1]), float(by[1])))
    area: float = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
    return width * height / area if area > 0.0 else 0.0


class RigIdentity:
    """The people of one clip and the rules that keep their ids."""

    def __init__(self, config: RigIdentityConfig) -> None:
        self.config: RigIdentityConfig = config
        self.people: dict[int, Person] = {}
        self._next_id: int = 0
        self._pending: list[tuple[Sighting, int]] = []
        """Detections of one camera that no other camera confirms, with their ticks in a row."""

    def measure(self, frame: int, fans: dict[int, list[RayFan]]) -> None:
        """Move people to where the live masks' rays meet (every frame, or only before :meth:`update`)."""
        for person_id, person_fans in fans.items():
            person: Person | None = self.people.get(person_id)
            point: Float64[ndarray, "3"] | None = meeting_point(person_fans) if person is not None else None
            if person is not None and point is not None:
                person.position, person.position_tick = point, frame

    def update(self, frame: int, sightings: list[Sighting], live: list[dict[int, Float32[ndarray, "4"]]]) -> IdentityPlan:
        """Give every detection of one frame a person id.

        Args:
            frame: Frame index.
            sightings: The detections of all cameras.
            live: Per camera, the box of each person's non-empty mask on this frame.

        Returns:
            The assignment, and the mask tracks to restart or join.
        """
        plan = IdentityPlan()
        for camera, boxes in enumerate(live):
            rows: list[int] = [row for row, s in enumerate(sightings) if s.camera == camera]
            self._assign_camera(frame, rows, sightings, boxes, plan)
        free: list[int] = [row for row in range(len(sightings)) if row not in plan.assigned]
        self._new_people(frame, free, sightings, len(live), plan)
        for row, person_id in plan.assigned.items():
            self.people[person_id].gallery.append(sightings[row].appearance)
        fans: dict[int, list[RayFan]] = {}
        for row, person_id in plan.assigned.items():
            fan: RayFan | None = sightings[row].fan
            if fan is not None:
                fans.setdefault(person_id, []).append(fan)
        self.measure(frame, fans)
        self._mark_restarts(sightings, live, plan)
        return plan

    def _look(self, person: Person, sighting: Sighting) -> float:
        """Best cosine similarity with the gallery."""
        return float((np.stack(person.gallery) @ sighting.appearance).max()) if person.gallery else 0.0

    def _assign_camera(
        self, frame: int, rows: list[int], sightings: list[Sighting], live: dict[int, Float32[ndarray, "4"]], plan: IdentityPlan
    ) -> None:
        """One-to-one match of one camera's detections to the known people."""
        cfg: RigIdentityConfig = self.config
        ids: list[int] = list(self.people)
        if not rows or not ids:
            return
        looks: Float64[ndarray, "p d"] = np.array([[self._look(self.people[i], sightings[row]) for row in rows] for i in ids])
        score: Float64[ndarray, "p d"] = np.full((len(ids), len(rows)), -1.0)
        for p, person_id in enumerate(ids):
            person: Person = self.people[person_id]
            age: int = frame - person.position_tick
            for d, row in enumerate(rows):
                sighting: Sighting = sightings[row]
                cover: float = covered_fraction(live[person_id], sighting.box_xyxy) if person_id in live else 0.0
                cover = cover if cover >= cfg.min_mask_cover else 0.0
                look: float = float(np.clip((looks[p, d] - 0.5) / 0.5, 0.0, 1.0))
                if person.position is not None and age <= cfg.stale_frames and sighting.fan is not None:
                    distance: float = fan_distance_m(sighting.fan, person.position)
                    if distance > cfg.place_gate_m + cfg.speed_m_per_frame * age:
                        continue
                    place: float = float(np.exp(-0.5 * (distance / cfg.place_sigma_m) ** 2))
                elif cover > 0.0:
                    place = 0.5
                else:
                    # Nothing but the look: a person who was away.
                    others: Float64[ndarray, "q"] = np.delete(looks[:, d], p)
                    if looks[p, d] < cfg.return_look or (len(others) and looks[p, d] < others.max() + cfg.return_margin):
                        continue
                    place = 0.0
                score[p, d] = cfg.place_weight * place + cfg.mask_weight * cover + cfg.look_weight * look
        matched_p, matched_d = linear_sum_assignment(-np.where(score >= 0.0, score + 1.0, 0.0))
        for p, d in zip(matched_p.tolist(), matched_d.tolist(), strict=True):
            if score[p, d] >= 0.0:
                plan.assigned[rows[d]] = ids[p]

    def _new_people(self, frame: int, free: list[int], sightings: list[Sighting], n_cameras: int, plan: IdentityPlan) -> None:
        """Group the unmatched detections over the cameras; a group is a new person or joins one that a camera saw alone."""
        cfg: RigIdentityConfig = self.config
        # People without a position take part with the detection they hold, so a second camera can confirm them.
        alone: list[int] = [row for row, person_id in plan.assigned.items() if self.people[person_id].position is None]
        rows: list[int] = [row for row in [*free, *alone] if sightings[row].fan is not None]
        fans: list[RayFan] = [fan for row in rows if (fan := sightings[row].fan) is not None]
        groups: list[RayGroup] = group_rays(fans, [sightings[row].camera for row in rows], max_distance_m=cfg.group_distance_m)
        singles: list[int] = [row for row in free if sightings[row].fan is None]
        for group in groups:
            members: list[int] = [rows[i] for i in group.rows]
            if group.position is None:
                singles += [row for row in members if row in free]
                continue
            known: list[int] = sorted({plan.assigned[row] for row in members if row in plan.assigned})
            person_id: int = known[0] if known else self._add(frame, group.position)
            for later in known[1:]:
                plan.joined[later] = person_id
                self.people[person_id].gallery.extend(self.people.pop(later).gallery)
            for row in members:
                plan.assigned[row] = person_id
        pending: list[tuple[Sighting, int]] = []
        for row in singles:
            sighting: Sighting = sightings[row]
            seen: int = 1 + max(
                (n for old, n in self._pending if old.camera == sighting.camera and covered_fraction(old.box_xyxy, sighting.box_xyxy) >= cfg.min_mask_cover),
                default=0,
            )
            if n_cameras == 1 or seen >= cfg.confirm_ticks:
                plan.assigned[row] = self._add(frame, None)
            else:
                pending.append((sighting, seen))
        self._pending = pending

    def _add(self, frame: int, position: Float64[ndarray, "3"] | None) -> int:
        """Start a person."""
        self.people[self._next_id] = Person(position=position, position_tick=frame, gallery=deque(maxlen=self.config.gallery_size))
        self._next_id += 1
        return self._next_id - 1

    def _mark_restarts(self, sightings: list[Sighting], live: list[dict[int, Float32[ndarray, "4"]]], plan: IdentityPlan) -> None:
        """A person whose new box covers another live mask better than its own had the wrong mask memory in that camera."""
        for row, person_id in plan.assigned.items():
            sighting: Sighting = sightings[row]
            boxes: dict[int, Float32[ndarray, "4"]] = {plan.joined.get(i, i): box for i, box in live[sighting.camera].items()}
            if person_id not in boxes:
                continue
            own: float = covered_fraction(boxes[person_id], sighting.box_xyxy)
            if own < self.config.min_mask_cover and any(covered_fraction(box, sighting.box_xyxy) > own for i, box in boxes.items() if i != person_id):
                plan.restart.add((sighting.camera, person_id))
