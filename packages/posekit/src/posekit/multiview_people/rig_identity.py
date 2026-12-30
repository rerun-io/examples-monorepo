"""One id per person over a whole camera rig: the decisions of one detection tick, without any model or GPU.

Between detection ticks the masks carry the ids. At a tick:

1. A live mask keeps the detection that overlaps it best. While people touch, nothing is re-assigned: a score that mixes
   place, mask and look creates swaps there (13-49 % wrong ids on hugging and ballroom boxes in simulation).
2. It is released only when the masks of the *other* cameras put the person somewhere else, ``contradiction_ticks`` times
   in a row. That repairs a camera whose masks slid onto the wrong person once people part.
3. A detection without a mask goes, by place, to a person whom another camera holds; if its box also shows somebody else,
   two other cameras must hold that person. A person of one camera has no place, only a ray that crosses many bodies: a
   second camera needs a third one that agrees, or ``confirm_ticks`` in a row, and a body that the other cameras already
   explain is never this person.
4. The other detections are grouped over the cameras by where their rays meet; no camera is a reference. A group is a
   person who was away from all cameras (by place while that is fresh, else by a look that clearly fits this person
   best), or a new one. Two cameras make a new person at once, one camera needs ``confirm_ticks``. A person of one camera
   keeps the id with ``Person.position`` None: nothing but the masks supports it. It is joined to another person only
   when rays and sizes agree ``confirm_ticks`` times in a row, never by look, and never when one camera has seen both.
"""

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from typing import NamedTuple

import numpy as np
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.optimize import linear_sum_assignment

from posekit.multiview_people.rays import RayFan, RayGroup, fan_distance_m, group_rays, meeting_point


@dataclass(frozen=True, slots=True)
class RigIdentityConfig:
    """Gates of the identity decisions (metres and frames)."""

    people: int | None = None
    """How many people the clip shows, if you know it: everybody in view, bystanders too. The first so many get an id, those
    whom most cameras see before the others, and nobody after them. None finds the number."""
    crowd_iou: float = 0.3
    """Two boxes of one camera that overlap this much are crowded."""
    min_mask_cover: float = 0.5
    """A detection can continue a live mask when it covers this fraction of it."""
    place_sigma_m: float = 0.25
    """Distance at which the place score falls to 0.61."""
    place_gate_m: float = 0.6
    """A detection or mask farther than this from a person's place is not that person."""
    contradiction_ticks: int = 2
    """Detection ticks in a row the other cameras must contradict a mask before it is released."""
    speed_m_per_frame: float = 0.05
    """The gate around a last known place grows by this per frame (1.5 m/s at 30 fps)."""
    stale_frames: int = 60
    """A place this old says nothing any more: only the look can bring the person back."""
    min_score: float = 0.35
    """Lowest score, 0.7 place + 0.3 look, at which a detection goes to a person without a mask in its camera."""
    place_look: float = 0.65
    """Cosine similarity below which a detection at the last place of a person who left is somebody else."""
    return_look: float = 0.8
    """Cosine similarity a person needs who comes back without a place."""
    return_margin: float = 0.05
    """How much better the returning person must fit than any other person."""
    group_distance_m: float = 0.35
    """Largest distance of the member rays to a new person's place."""
    confirm_ticks: int = 2
    """Detection ticks in a row before a person that only one camera of a rig sees gets an id."""
    gallery_size: int = 32
    """Appearance vectors kept per person."""

    def __post_init__(self) -> None:
        if self.people is not None and self.people < 1:
            raise ValueError(f"the number of people must be 1 or more, or None to find it, not {self.people}")


class Overlap(NamedTuple):
    """How a detection lies on a live mask."""

    iou: float
    """Intersection over union."""
    cover: float
    """Fraction of the live mask that the detection covers."""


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
    overlaps: dict[int, Overlap] = field(default_factory=dict)
    """Person id -> overlap with that person's live mask in this camera."""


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
    crowded: set[int] = field(default_factory=set)
    """Rows whose box also shows another person. Which of the two it belongs to is close to chance: a mask that holds its
    person must not be re-anchored on such a box."""
    released: set[tuple[int, int]] = field(default_factory=set)
    """``(camera, person id)`` whose mask shows someone else: forget its memory before any new prompt."""
    joined: dict[int, int] = field(default_factory=dict)
    """Ids that turned out to be another, older person: ``{later id: first id}``."""
    surplus: set[int] = field(default_factory=set)
    """Cameras that see somebody who gets no id, because the known number is reached."""


@dataclass(slots=True)
class Surplus:
    """Somebody beyond the known number of people, in one camera."""

    first: int
    """First frame of such a detection."""
    passes: int = 1
    """Detection passes with one."""


def box_overlap(live: Float32[ndarray, "4"], detection: Float32[ndarray, "4"]) -> Overlap:
    """The overlap of two boxes, for detectors without masks."""
    width: float = max(0.0, min(float(live[2]), float(detection[2])) - max(float(live[0]), float(detection[0])))
    height: float = max(0.0, min(float(live[3]), float(detection[3])) - max(float(live[1]), float(detection[1])))
    live_area: float = max(0.0, float(live[2] - live[0])) * max(0.0, float(live[3] - live[1]))
    detection_area: float = max(0.0, float(detection[2] - detection[0])) * max(0.0, float(detection[3] - detection[1]))
    inside: float = width * height
    union: float = live_area + detection_area - inside
    return Overlap(iou=inside / union if union > 0.0 else 0.0, cover=inside / live_area if live_area > 0.0 else 0.0)


LiveFans = list[dict[int, RayFan | None]]
"""Per camera, the rays of each person's non-empty mask."""


class RigIdentity:
    """The people of one clip and the rules that keep their ids."""

    def __init__(self, config: RigIdentityConfig) -> None:
        self.config: RigIdentityConfig = config
        self.people: dict[int, Person] = {}
        self._next_id: int = 0
        self._strikes: dict[tuple[int, int], int] = {}
        """Detection ticks in a row each ``(camera, person)`` mask was contradicted by the other cameras."""
        self._pending: list[tuple[Sighting, int]] = []
        """Detections of one camera that no other camera confirms, with their ticks in a row."""
        self._apart: set[tuple[int, int]] = set()
        """Pairs ``(lower id, higher id)`` that one camera detected side by side: two people, never to be joined."""
        self._join_votes: dict[tuple[int, int], int] = {}
        """Detection ticks in a row in which two ids stood in one place."""
        self.surplus: dict[int, Surplus] = {}
        """Camera -> people without an id there, because the known number was reached."""
        self._second_views: dict[tuple[int, int], tuple[Float32[ndarray, "4"], int]] = {}
        """``(camera, person)`` -> the free box on which one ray put a person of one camera, and the ticks in a row it was there."""

    def update(self, frame: int, sightings: list[Sighting], live: LiveFans) -> IdentityPlan:
        """Give every detection of one frame a person id.

        Args:
            frame: Frame index.
            sightings: The detections of all cameras.
            live: Per camera, the rays of each person's non-empty mask on this frame (None without calibration).

        Returns:
            The assignment, and the masks to release or rename.
        """
        plan = IdentityPlan()
        plan.crowded = {row for row, s in enumerate(sightings) if self._is_crowded(s, sightings)}
        plan.released = self._contradicted(live)
        held: LiveFans = [{i: fan for i, fan in fans.items() if (camera, i) not in plan.released} for camera, fans in enumerate(live)]
        for camera in range(len(live)):
            rows: list[int] = [row for row, s in enumerate(sightings) if s.camera == camera]
            self._keep_masks(rows, sightings, held[camera], plan)
            self._find_known([row for row in rows if row not in plan.assigned], sightings, held, camera, plan)
        free: list[int] = [row for row in range(len(sightings)) if row not in plan.assigned]
        explained: set[int] = {row for row in free if self._on_known_body(sightings[row], held)}
        self._find_second_views([row for row in free if row not in explained], sightings, held, plan)
        self._new_people(frame, [row for row in free if row not in plan.assigned], explained, sightings, held, plan)
        for camera in plan.surplus:
            self.surplus.setdefault(camera, Surplus(first=frame, passes=0)).passes += 1
        self._join_doubles(sightings, held, plan)
        self._learn(frame, sightings, held, plan)
        return plan

    def _is_crowded(self, sighting: Sighting, sightings: list[Sighting]) -> bool:
        """Another detection overlaps the box, or the box covers the live masks of two people (one box for both)."""
        covered: int = sum(overlap.cover >= self.config.min_mask_cover for overlap in sighting.overlaps.values())
        return covered > 1 or any(
            other is not sighting and other.camera == sighting.camera and box_overlap(other.box_xyxy, sighting.box_xyxy).iou >= self.config.crowd_iou
            for other in sightings
        )

    def _others(self, person_id: int, camera: int, live: LiveFans) -> list[RayFan]:
        """The rays of a person's masks in all cameras but one."""
        return [fan for c, fans in enumerate(live) if c != camera and (fan := fans.get(person_id)) is not None]

    def _held_distance_m(self, fan: RayFan, others: list[RayFan]) -> float | None:
        """How far rays pass from a person whom other cameras hold; None when those give no place.

        With one other camera the two rays only have to meet, at a size that fits both boxes.
        """
        point: Float64[ndarray, "3"] | None = self._agreed_point(others) if len(others) >= 2 else None
        if point is not None:
            return fan_distance_m(fan, point)
        pairs: list[RayGroup] = group_rays([fan, others[0]], [0, 1], max_distance_m=self.config.group_distance_m) if len(others) == 1 else []
        if pairs and pairs[0].position is not None:
            return 2.0 * fan_distance_m(fan, pairs[0].position)
        return None

    def _agreed_point(self, fans: list[RayFan]) -> Float64[ndarray, "3"] | None:
        """Where rays meet, if at least half of them (and two) pass close to it."""
        point: Float64[ndarray, "3"] | None = meeting_point(fans)
        if point is None:
            return None
        near: int = sum(fan_distance_m(fan, point) <= self.config.group_distance_m for fan in fans)
        return point if near >= max(2, (len(fans) + 1) // 2) else None

    def _contradicted(self, live: LiveFans) -> set[tuple[int, int]]:
        """Masks that the other cameras contradicted long enough; at most one camera per person and tick, the worst."""
        strikes: dict[tuple[int, int], int] = {}
        worst: dict[int, tuple[float, int]] = {}
        for camera, fans in enumerate(live):
            for person_id, fan in fans.items():
                others: list[RayFan] = self._others(person_id, camera, live)
                if fan is None or person_id not in self.people or len(others) < 2:
                    continue  # one other camera cannot say which of the two is wrong
                point: Float64[ndarray, "3"] | None = self._agreed_point(others)
                distance: float = 0.0 if point is None else fan_distance_m(fan, point)
                if distance <= self.config.place_gate_m:
                    continue
                strikes[camera, person_id] = self._strikes.get((camera, person_id), 0) + 1
                if strikes[camera, person_id] >= self.config.contradiction_ticks and distance > worst.get(person_id, (0.0, 0))[0]:
                    worst[person_id] = (distance, camera)
        released: set[tuple[int, int]] = {(camera, person_id) for person_id, (_, camera) in worst.items()}
        self._strikes = {key: count for key, count in strikes.items() if key not in released}
        return released

    def _keep_masks(self, rows: list[int], sightings: list[Sighting], live: dict[int, RayFan | None], plan: IdentityPlan) -> None:
        """Rule 1: one-to-one between one camera's live masks and detections, by overlap."""
        ids: list[int] = [person_id for person_id in live if person_id in self.people]
        if not rows or not ids:
            return
        iou: Float64[ndarray, "p d"] = np.zeros((len(ids), len(rows)))
        for d, row in enumerate(rows):
            for p, person_id in enumerate(ids):
                overlap: Overlap = sightings[row].overlaps.get(person_id, Overlap(0.0, 0.0))
                if overlap.cover >= self.config.min_mask_cover:
                    iou[p, d] = overlap.iou
        for p, d in zip(*linear_sum_assignment(-iou), strict=True):
            if iou[p, d] > 0.0:
                plan.assigned[rows[int(d)]] = ids[int(p)]

    def _look(self, person: Person, sighting: Sighting) -> float:
        """Best cosine similarity with the gallery."""
        return float((np.stack(person.gallery) @ sighting.appearance).max()) if person.gallery else 0.0

    def _score(self, distance_m: float, look: float, age: int) -> float:
        """0.7 place + 0.3 look for a place measured ``age`` frames ago; 0 outside the gate or below ``min_score``."""
        cfg: RigIdentityConfig = self.config
        drift: float = cfg.speed_m_per_frame * age
        if distance_m > cfg.place_gate_m + drift:
            return 0.0
        score: float = 0.7 * float(np.exp(-0.5 * (distance_m / (cfg.place_sigma_m + drift)) ** 2)) + 0.3 * float(np.clip((look - 0.5) / 0.4, 0.0, 1.0))
        return score if score >= cfg.min_score else 0.0

    def _find_known(self, rows: list[int], sightings: list[Sighting], live: LiveFans, camera: int, plan: IdentityPlan) -> None:
        """Rule 3: free detections of one camera to people whom other cameras hold and whose place was measured."""
        others: dict[int, list[RayFan]] = {
            i: fans
            for i, person in self.people.items()
            if person.position is not None and i not in live[camera] and (fans := self._others(i, camera, live))
        }
        if not rows or not others:
            return
        ids: list[int] = list(others)
        score: Float64[ndarray, "p d"] = np.zeros((len(ids), len(rows)))
        for p, person_id in enumerate(ids):
            for d, row in enumerate(rows):
                fan: RayFan | None = sightings[row].fan
                if row in plan.crowded and len(others[person_id]) < 2:
                    continue  # the box also shows somebody else, and one ray crosses many bodies
                distance: float | None = None if fan is None else self._held_distance_m(fan, others[person_id])
                if distance is not None:
                    score[p, d] = self._score(distance, self._look(self.people[person_id], sightings[row]), age=0)
        for p, d in zip(*linear_sum_assignment(-score), strict=True):
            if score[p, d] > 0.0:
                plan.assigned[rows[int(d)]] = ids[int(p)]

    def _on_known_body(self, sighting: Sighting, live: LiveFans) -> bool:
        """A person with a mask in this camera stands where the box points, as two or more other cameras say."""
        fan: RayFan | None = sighting.fan
        if fan is None:
            return False
        for person_id in live[sighting.camera]:
            others: list[RayFan] = self._others(person_id, sighting.camera, live)
            point: Float64[ndarray, "3"] | None = self._agreed_point(others) if len(others) >= 2 else None
            if point is not None and fan_distance_m(fan, point) <= self.config.group_distance_m:
                return True
        return False

    def _on_undetected_mask(self, sighting: Sighting, sightings: list[Sighting], plan: IdentityPlan) -> bool:
        """The box lies on a mask that no detection continues: a half-hidden person, of whom the detector sees a part."""
        detected: set[int] = {i for row, i in plan.assigned.items() if sightings[row].camera == sighting.camera}
        return any(overlap.iou >= self.config.crowd_iou for i, overlap in sighting.overlaps.items() if i not in detected)

    def _find_second_views(self, free: list[int], sightings: list[Sighting], live: LiveFans, plan: IdentityPlan) -> None:
        """Rule 3 for people whom one camera holds: free detections of the other cameras."""
        views: dict[tuple[int, int], tuple[Float32[ndarray, "4"], int]] = {}
        for person_id, person in self.people.items():
            holders: list[int] = [camera for camera, fans in enumerate(live) if fans.get(person_id) is not None]
            if person.position is not None or len(holders) != 1:
                continue
            held: RayFan | None = live[holders[0]][person_id]
            assert held is not None
            rows: list[int] = [
                row
                for row in free
                if row not in plan.assigned and row not in plan.crowded and sightings[row].fan is not None and person_id not in live[sightings[row].camera]
            ]
            fans: list[RayFan] = [held, *(fan for row in rows if (fan := sightings[row].fan) is not None)]
            cameras: list[int] = [holders[0], *(sightings[row].camera for row in rows)]
            for group in group_rays(fans, cameras, max_distance_m=self.config.group_distance_m):
                if 0 not in group.rows or group.position is None:
                    continue
                members: list[int] = [rows[i - 1] for i in group.rows if i > 0]
                for row in members:
                    key: tuple[int, int] = (sightings[row].camera, person_id)
                    old = self._second_views.get(key)
                    box: Float32[ndarray, "4"] = sightings[row].box_xyxy
                    same_body: bool = old is not None and box_overlap(old[0], box).iou >= 0.3
                    views[key] = (box, 1 + (old[1] if old is not None and same_body else 0))
                    if len(members) >= 2 or views[key][1] >= self.config.confirm_ticks:
                        plan.assigned[row] = person_id
        self._second_views = views

    def _returning(
        self, frame: int, rows: list[int], position: Float64[ndarray, "3"] | None, sightings: list[Sighting], live: LiveFans, plan: IdentityPlan
    ) -> int | None:
        """The person, away from all cameras, that a group of detections (or one camera's detection) shows."""
        cfg: RigIdentityConfig = self.config
        present: set[int] = {i for fans in live for i in fans} | set(plan.assigned.values())
        looks: dict[int, float] = {i: float(np.mean([self._look(person, sightings[row]) for row in rows])) for i, person in self.people.items()}
        best: tuple[float, int] | None = None
        for person_id, person in self.people.items():
            if person_id in present:
                continue
            age: int = frame - person.position_tick
            fan: RayFan | None = sightings[rows[0]].fan
            score: float = 0.0
            if person.position is not None and age <= cfg.stale_frames and (position is not None or fan is not None):
                if position is not None and looks[person_id] >= cfg.place_look:
                    score = self._score(float(np.linalg.norm(position - person.position)), looks[person_id], age)
                elif position is None and fan is not None and looks[person_id] >= cfg.return_look:
                    # One ray crosses many places: the look has to fit as well.
                    score = self._score(fan_distance_m(fan, person.position), looks[person_id], age)
            else:
                rival: float = max((look for i, look in looks.items() if i != person_id), default=0.0)
                if looks[person_id] >= max(cfg.return_look, rival + cfg.return_margin):
                    score = looks[person_id]
            if score > 0.0 and (best is None or score > best[0]):
                best = (score, person_id)
        return None if best is None else best[1]

    def _new_people(
        self, frame: int, free: list[int], explained: set[int], sightings: list[Sighting], live: LiveFans, plan: IdentityPlan
    ) -> None:
        """Rule 4: group the free detections; a group is a person who comes back or a new one.

        A detection on a body that is already ``explained`` counts only when a second camera has one there too.
        """
        seen: list[int] = [row for row in free if sightings[row].fan is not None]
        fans: list[RayFan] = [fan for row in seen if (fan := sightings[row].fan) is not None]
        groups: list[RayGroup] = group_rays(fans, [sightings[row].camera for row in seen], max_distance_m=self.config.group_distance_m, looks=np.stack([sightings[row].appearance for row in seen]) if seen else None)
        singles: list[int] = [row for row in free if sightings[row].fan is None]
        for group in groups:
            rows: list[int] = [seen[i] for i in group.rows]
            if group.position is None:
                singles += rows
                continue
            person_id: int | None = self._returning(frame, rows, group.position, sightings, live, plan)
            if person_id is None and self._complete:
                plan.surplus |= {sightings[row].camera for row in rows if row not in explained}
            elif person_id is None:
                person_id = self._add(frame, group.position)
            if person_id is not None:
                plan.assigned |= dict.fromkeys(rows, person_id)
        waiting: list[int] = []
        for row in singles:
            if row in explained or self._on_undetected_mask(sightings[row], sightings, plan):
                continue
            back: int | None = self._returning(frame, [row], None, sightings, live, plan)
            if back is None:
                waiting.append(row)
            else:
                plan.assigned[row] = back
        self._confirm_singles(frame, waiting, sightings, len(live), plan)

    def _join_doubles(self, sightings: list[Sighting], live: LiveFans, plan: IdentityPlan) -> None:
        """Join two ids that no camera holds together and whose detections meet in one point, tick after tick."""
        for camera in range(len(live)):
            here: list[int] = sorted(person_id for row, person_id in plan.assigned.items() if sightings[row].camera == camera)
            self._apart |= set(combinations(here, 2))
        held: dict[int, dict[int, RayFan]] = {}
        for row, person_id in plan.assigned.items():
            fan: RayFan | None = sightings[row].fan
            if fan is not None:
                held.setdefault(person_id, {})[sightings[row].camera] = fan
        votes: dict[tuple[int, int], int] = {}
        for first, later in combinations(sorted(held), 2):
            if (first, later) in self._apart or held[first].keys() & held[later].keys() or any(first in fans and later in fans for fans in live):
                continue
            cameras: list[int] = [*held[first], *held[later]]
            groups: list[RayGroup] = group_rays([*held[first].values(), *held[later].values()], cameras, max_distance_m=self.config.group_distance_m)
            if len(groups) == 1 and groups[0].position is not None:
                votes[first, later] = self._join_votes.get((first, later), 0) + 1
        self._join_votes = votes
        for (first, later), count in votes.items():
            # An earlier join of this loop hands its "never together" pairs on, so ask again.
            if count >= self.config.confirm_ticks and first in self.people and later in self.people and (first, later) not in self._apart:
                self._join(later, first, plan)

    def _join(self, later: int, first: int, plan: IdentityPlan) -> None:
        """Two ids are one person: the first keeps everything of the later one."""
        plan.joined[later] = first
        self._apart = {(min(a, b), max(a, b)) for a, b in ((first if i == later else i, first if j == later else j) for i, j in self._apart)}
        self.people[first].gallery.extend(self.people.pop(later).gallery)
        for row, person_id in plan.assigned.items():
            if person_id == later:
                plan.assigned[row] = first
        self._strikes = {key: count for key, count in self._strikes.items() if key[1] != later}

    def _confirm_singles(self, frame: int, rows: list[int], sightings: list[Sighting], n_cameras: int, plan: IdentityPlan) -> None:
        """A person that one camera sees gets an id when it is seen again; with a single camera, at once."""
        pending: list[tuple[Sighting, int]] = []
        for row in rows:
            sighting: Sighting = sightings[row]
            seen: int = 1 + max(
                (n for old, n in self._pending if old.camera == sighting.camera and box_overlap(old.box_xyxy, sighting.box_xyxy).iou >= 0.3), default=0
            )
            if self._complete:
                pending.append((sighting, seen))
                if seen >= self.config.confirm_ticks:
                    plan.surplus.add(sighting.camera)
            elif n_cameras == 1 or seen >= self.config.confirm_ticks:
                plan.assigned[row] = self._add(frame, None)
            else:
                pending.append((sighting, seen))
        self._pending = pending

    @property
    def _complete(self) -> bool:
        """Everybody whom the clip is known to show has an id."""
        return self.config.people is not None and len(self.people) >= self.config.people

    def _add(self, frame: int, position: Float64[ndarray, "3"] | None) -> int:
        """Start a person."""
        self.people[self._next_id] = Person(position=position, position_tick=frame, gallery=deque(maxlen=self.config.gallery_size))
        self._next_id += 1
        return self._next_id - 1

    def _learn(self, frame: int, sightings: list[Sighting], live: LiveFans, plan: IdentityPlan) -> None:
        """Update galleries from clean detections, and places from the masks and the detections without a mask."""
        fans: dict[int, list[RayFan]] = {}
        for person_fans in live:
            for person_id, fan in person_fans.items():
                if fan is not None:
                    fans.setdefault(plan.joined.get(person_id, person_id), []).append(fan)
        for row, person_id in plan.assigned.items():
            sighting: Sighting = sightings[row]
            gallery: deque[Float32[ndarray, "d"]] = self.people[person_id].gallery
            if row not in plan.crowded or not gallery:
                gallery.append(sighting.appearance)
            if sighting.fan is not None and person_id not in live[sighting.camera]:
                fans.setdefault(person_id, []).append(sighting.fan)
        for person_id, person_fans in fans.items():
            point: Float64[ndarray, "3"] | None = self._agreed_point(person_fans) if person_id in self.people else None
            if point is not None:
                self.people[person_id].position, self.people[person_id].position_tick = point, frame
