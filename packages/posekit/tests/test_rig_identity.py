"""Person ids from 3D positions over all cameras: pure numpy, simulated people on a ring rig."""

from dataclasses import replace

import numpy as np
import pytest
from jaxtyping import Float32, Float64
from numpy import ndarray
from test_person_rays import RING, look_at

from posekit.multiview_people.rays import RayFan, box_fan
from posekit.multiview_people.rig_identity import IdentityPlan, RigIdentity, RigIdentityConfig, Sighting, box_overlap

FOCAL, WIDTH, HEIGHT = 500.0, 1280, 720


class Rig:
    """Upright pinhole cameras; draws the box of a 1.7 m tall, 0.5 m wide person."""

    def __init__(self, positions: Float64[ndarray, "c 3"]) -> None:
        self.poses: list[Float64[ndarray, "4 4"]] = []
        for position in positions:
            pose: Float64[ndarray, "4 4"] = np.eye(4)
            pose[:3, :3], pose[:3, 3] = look_at(position, np.array([0.0, 0.0, 0.9])), position
            self.poses.append(pose)

    def fan(self, camera: int, box: Float32[ndarray, "4"]) -> RayFan:
        centre: Float64[ndarray, "2"] = np.array([WIDTH / 2, HEIGHT / 2])
        return box_fan(box.astype(np.float64), lambda uv: np.column_stack([(uv - centre) / FOCAL, np.ones(len(uv))]), self.poses[camera])

    def box(self, camera: int, person_xy: tuple[float, float]) -> Float32[ndarray, "4"]:
        pose: Float64[ndarray, "4 4"] = self.poses[camera]
        points: list[Float64[ndarray, "3"]] = [np.array([*person_xy, z]) + s * pose[:3, 0] for z in (0.0, 1.7) for s in (-0.25, 0.25)]
        cam: Float64[ndarray, "4 3"] = (np.stack(points) - pose[:3, 3]) @ pose[:3, :3]
        uv: Float64[ndarray, "4 2"] = cam[:, :2] / cam[:, 2:] * FOCAL + np.array([WIDTH / 2, HEIGHT / 2])
        return np.array([*uv.min(axis=0), *uv.max(axis=0)], dtype=np.float32)


def look(person: int, noise: int = 0) -> Float32[ndarray, "8"]:
    """A unit appearance vector per person."""
    vector: Float32[ndarray, "8"] = np.full(8, 0.2, np.float32)
    vector[person] = 1.0
    vector[(person + noise) % 8] += 0.05 * noise
    return vector / np.linalg.norm(vector)


def see(rig: Rig, tick_people: dict[int, tuple[float, float]], hidden: set[tuple[int, int]] | None = None) -> tuple[list[Sighting], list[int]]:
    """Sightings of all people in all cameras but the ``(camera, person)`` pairs in ``hidden``, and who each one is."""
    sightings: list[Sighting] = []
    who: list[int] = []
    for camera in range(len(rig.poses)):
        for person, xy in tick_people.items():
            if (camera, person) in (hidden or set()):
                continue
            box: Float32[ndarray, "4"] = rig.box(camera, xy)
            sightings.append(Sighting(camera=camera, box_xyxy=box, score=0.9, fan=rig.fan(camera, box), appearance=look(person)))
            who.append(person)
    return sightings, who


def ids_of(plan: IdentityPlan, who: list[int]) -> dict[int, set[int]]:
    """The ids each real person got in this plan."""
    found: dict[int, set[int]] = {}
    for row, person_id in plan.assigned.items():
        found.setdefault(who[row], set()).add(person_id)
    return found


def step(identity: RigIdentity, rig: Rig, frame: int, sightings: list[Sighting], live: list[dict[int, Float32[ndarray, "4"]]]) -> IdentityPlan:
    """One detection tick with the live masks given as boxes."""
    covering: list[Sighting] = [
        replace(s, overlaps={i: box_overlap(box, s.box_xyxy) for i, box in live[s.camera].items()}) for s in sightings
    ]
    return identity.update(frame, covering, [{i: rig.fan(camera, box) for i, box in boxes.items()} for camera, boxes in enumerate(live)])


def live_boxes(plan: IdentityPlan, sightings: list[Sighting], cameras: int) -> list[dict[int, Float32[ndarray, "4"]]]:
    """What a perfect mask tracker would hold after the plan: the assigned boxes."""
    live: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in range(cameras)]
    for row, person_id in plan.assigned.items():
        live[sightings[row].camera][person_id] = sightings[row].box_xyxy
    return live


def test_first_look_gives_one_id_per_person_in_all_cameras() -> None:
    """No reference camera: a person that the first cameras do not see gets an id too."""
    rig = Rig(RING)
    sightings, who = see(rig, {0: (0.5, 0.2), 1: (-0.6, -0.4), 2: (0.1, 1.2)}, hidden={(0, 2), (1, 2), (2, 0)})
    plan: IdentityPlan = step(RigIdentity(RigIdentityConfig()), rig, 0, sightings, [{} for _ in RING])
    ids = ids_of(plan, who)
    assert all(len(v) == 1 for v in ids.values()) and len(set.union(*ids.values())) == 3
    assert len(plan.assigned) == len(sightings)


def test_ids_hold_while_people_cross() -> None:
    """Two people walk through each other's places; every camera keeps their ids."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    live: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in RING]
    seen: dict[int, set[int]] = {}
    for tick in range(21):
        x: float = -1.0 + 0.1 * tick
        sightings, who = see(rig, {0: (x, 0.15), 1: (-x, -0.15)})
        # The mask tracker holds the ids of the last plan on the boxes of this frame.
        live = [{next(iter(seen[p])): rig.box(c, xy) for p, xy in ((0, (x, 0.15)), (1, (-x, -0.15)))} for c in range(len(RING))] if seen else live
        plan: IdentityPlan = step(identity, rig, tick * 5, sightings, live)
        assert not plan.released
        clean: IdentityPlan = IdentityPlan(assigned={row: i for row, i in plan.assigned.items() if row not in plan.crowded})
        for person, ids in ids_of(clean, who).items():
            seen.setdefault(person, set()).update(ids)
    assert len(seen[0]) == len(seen[1]) == 1 and seen[0] != seen[1]


def test_masks_swapped_in_one_camera_are_swapped_back() -> None:
    """The mask tracker of one camera exchanged two people; the other cameras put it right, after a second look."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    people: dict[int, tuple[float, float]] = {0: (0.0, 0.8), 1: (0.0, -0.8)}
    sightings, who = see(rig, people)
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{} for _ in RING])
    truth: dict[int, set[int]] = ids_of(plan, who)
    live = live_boxes(plan, sightings, len(RING))
    first, second = sorted(live[3])
    live[3] = {first: live[3][second], second: live[3][first]}
    plan = step(identity, rig, 5, sightings, live)
    assert not plan.released  # one contradiction is not enough
    plan = step(identity, rig, 10, sightings, live)
    assert plan.released == {(3, first), (3, second)}
    assert ids_of(plan, who) == truth


def test_contact_never_moves_an_id() -> None:
    """Two people in like clothes hug and turn; noisy boxes, and one box where they coincide: no id moves."""
    rig = Rig(RING[:4])
    identity = RigIdentity(RigIdentityConfig())
    rng = np.random.default_rng(0)
    live: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in range(4)]
    truth: dict[int, int] = {}
    for tick in range(40):
        angle: float = 0.15 * tick
        reach: float = 0.8 if tick < 3 else 0.12
        people = {0: (reach * np.cos(angle), reach * np.sin(angle)), 1: (-reach * np.cos(angle), -reach * np.sin(angle))}
        sightings, who = see(rig, people)
        kept: list[int] = [
            row
            for row, s in enumerate(sightings)
            if not any(o.camera == s.camera and box_overlap(o.box_xyxy, s.box_xyxy).iou > 0.75 for o in sightings[:row])
        ]
        noisy = [
            replace(sightings[row], box_xyxy=sightings[row].box_xyxy + rng.normal(0.0, 4.0, 4).astype(np.float32), appearance=look(0)) for row in kept
        ]
        live = [{person_id: rig.box(c, people[person]) for person_id, person in truth.items()} for c in range(4)] if tick else live
        plan = step(identity, rig, tick * 5, noisy, live)
        assert not plan.released and not plan.joined
        for row, person_id in plan.assigned.items():
            if row not in plan.crowded:  # a crowded box anchors no mask
                assert truth.setdefault(person_id, who[kept[row]]) == who[kept[row]]
    assert len(truth) == 2


def test_a_person_who_enters_later_or_was_hidden_gets_a_mask_in_every_camera() -> None:
    """A known person that appears in a new camera keeps the id there; a new person gets a new one."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.5, 0.0)}, hidden={(4, 0)})
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{} for _ in RING])
    known: int = ids_of(plan, who)[0].pop()
    sightings, who = see(rig, {0: (0.5, 0.1), 1: (-0.8, 0.0)})
    plan = step(identity, rig, 5, sightings, live_boxes(plan, *[see(rig, {0: (0.5, 0.0)}, hidden={(4, 0)})[0]], len(RING)))
    ids = ids_of(plan, who)
    assert ids[0] == {known} and len(ids[1]) == 1 and ids[1] != {known}
    assert len(plan.assigned) == 12


def test_a_person_who_comes_back_keeps_the_id() -> None:
    """After ten seconds away the place is stale: the look decides, with a clear margin to the others."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.5, 0.0), 1: (-0.8, 0.0)})
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{} for _ in RING])
    truth: dict[int, set[int]] = ids_of(plan, who)
    alone, who_alone = see(rig, {1: (-0.8, 0.0)})
    for tick in range(5, 300, 5):
        plan = step(identity, rig, tick, alone, live_boxes(plan, alone if tick > 5 else sightings, len(RING)))
        assert ids_of(plan, who_alone)[1] == truth[1]
    both, who_both = see(rig, {0: (1.5, 1.5), 1: (-0.8, 0.0)})
    plan = step(identity, rig, 300, both, live_boxes(plan, alone, len(RING)))
    assert ids_of(plan, who_both) == truth


def test_one_camera_keeps_ids_by_mask_and_look() -> None:
    """Without a second camera there is no 3D: the live masks carry the ids and a new box starts a person."""
    rig = Rig(RING[:1])
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.0, 0.9)})
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{}])
    first: int = plan.assigned[0]
    live = live_boxes(plan, sightings, 1)
    sightings, who = see(rig, {0: (0.0, 1.0), 1: (0.0, -1.0)})
    plan = step(identity, rig, 5, sightings, live)
    ids = ids_of(plan, who)
    assert ids[0] == {first} and len(ids[1]) == 1 and ids[1] != {first}


def test_two_ids_of_one_person_are_joined() -> None:
    """Two cameras first see a person alone, each under its own id; when their rays meet the later id joins the first."""
    rig = Rig(RING[:3])
    identity = RigIdentity(RigIdentityConfig())
    sightings, _ = see(rig, {0: (0.3, 0.0)}, hidden={(1, 0), (2, 0)})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{}, {}, {}]
    for tick in (0, 5, 10):
        plan: IdentityPlan = step(identity, rig, tick, sightings, live)
        live = live_boxes(plan, sightings, 3)
    first: int = next(iter(live[0]))
    sightings, _ = see(rig, {0: (0.3, 0.0)})
    plan = step(identity, rig, 15, sightings, live)
    assert set(plan.assigned.values()) == {first} and len(plan.assigned) == 3


def test_two_cameras_are_enough_for_new_people_and_late_entry() -> None:
    """With two cameras the rays only have to meet; the ids still agree between them."""
    rig = Rig(RING[:2])
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.5, 0.6), 1: (-0.7, -0.5)}, hidden={(1, 1)})
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{}, {}])
    assert len(ids_of(plan, who)[0]) == 1
    live = live_boxes(plan, sightings, 2)
    sightings, who = see(rig, {0: (0.5, 0.6), 1: (-0.7, -0.5)})
    plan = step(identity, rig, 5, sightings, live)
    ids = ids_of(plan, who)
    assert len(ids[0]) == len(ids[1]) == 1 and ids[0] != ids[1]


def test_a_crowded_box_does_not_teach_the_look() -> None:
    """A box that shows two people is marked, and the galleries stay clean."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.0, 0.8), 1: (0.0, -0.8)})
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{} for _ in RING])
    before: list[int] = [len(person.gallery) for person in identity.people.values()]
    close = {0: (0.0, 0.05), 1: (0.0, -0.05)}
    ids: dict[int, int] = {who[row]: person_id for row, person_id in plan.assigned.items()}
    sightings, _ = see(rig, close)
    plan = step(identity, rig, 5, sightings, [{ids[p]: rig.box(c, xy) for p, xy in close.items()} for c in range(len(RING))])
    assert plan.crowded == set(range(len(sightings)))
    assert [len(person.gallery) for person in identity.people.values()] == before


def test_a_stranger_beside_a_hidden_person_does_not_take_the_id() -> None:
    """Someone else, half a metre from where a person was last seen, gets a new id."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, _ = see(rig, {0: (0.0, 0.0)})
    step(identity, rig, 0, sightings, [{} for _ in RING])
    sightings, _ = see(rig, {1: (0.0, 0.58)})
    plan: IdentityPlan = step(identity, rig, 5, [replace(s, appearance=np.eye(8, dtype=np.float32)[7]) for s in sightings], [{} for _ in RING])
    assert set(plan.assigned.values()) == {1}


def test_one_camera_people_are_confirmed_late_and_never_joined_by_guess() -> None:
    """Held by one camera for a long time, then seen by a second: the rays meet and the id stays one."""
    rig = Rig(RING[:3])
    identity = RigIdentity(RigIdentityConfig())
    hidden: set[tuple[int, int]] = {(1, 0), (2, 0)}
    alone, _ = see(rig, {0: (0.3, 0.4)}, hidden=hidden)
    live: list[dict[int, Float32[ndarray, "4"]]] = [{}, {}, {}]
    for tick in range(0, 100, 5):
        plan: IdentityPlan = step(identity, rig, tick, alone, live)
        live = live_boxes(plan, alone, 3)
    assert identity.people[0].position is None
    seen, _ = see(rig, {0: (0.3, 0.4)}, hidden={(2, 0)})
    seen = [replace(s, appearance=look(4)) if s.camera == 1 else s for s in seen]
    assert len(step(identity, rig, 100, seen, live).assigned) == 1  # one ray crosses many bodies: once could be chance
    plan = step(identity, rig, 105, seen, live)
    assert plan.assigned == {0: 0, 1: 0} and list(identity.people) == [0] and identity.people[0].position is not None


def test_joined_ids_leave_no_row_behind() -> None:
    """One person under two ids in two cameras, and a detection of the later id elsewhere: every row gets the first id."""
    rig = Rig(RING[:3])
    identity = RigIdentity(RigIdentityConfig())
    sightings, _ = see(rig, {0: (0.3, 0.4)})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{0: sightings[0].box_xyxy}, {1: sightings[1].box_xyxy}, {}]
    for person_id in (0, 1):
        assert identity._add(0, None) == person_id
        identity.people[person_id].gallery.append(look(0))
    assert not step(identity, rig, 100, sightings, live).joined  # once could be chance
    plan: IdentityPlan = step(identity, rig, 105, sightings, live)
    assert plan.joined == {1: 0}
    assert set(plan.assigned.values()) == {0} and len(plan.assigned) == 3 and list(identity.people) == [0]


def test_two_people_once_seen_side_by_side_are_never_joined() -> None:
    """All cameras told them apart; later each is left in one camera, and their two rays happen to meet."""
    rig = Rig(np.array([[4.0, 0.0, 1.6], [0.0, 4.0, 1.6], [-4.0, 0.5, 1.6]]))
    identity = RigIdentity(RigIdentityConfig())
    people: dict[int, tuple[float, float]] = {0: (1.0, 0.0), 1: (0.0, 1.0)}
    sightings, who = see(rig, people)
    plan: IdentityPlan = step(identity, rig, 0, sightings, [{} for _ in range(3)])
    ids: dict[int, int] = {person: found.pop() for person, found in ids_of(plan, who).items()}
    assert ids[0] != ids[1]
    for alone in ({(0, 1), (1, 0), (2, 0), (2, 1)}, {(0, 0), (1, 1), (2, 0), (2, 1)}):
        left, who = see(rig, people, hidden=alone)
        live = [{} for _ in range(3)]
        for sighting, person in zip(left, who, strict=True):
            live[sighting.camera][ids[person]] = sighting.box_xyxy
        for frame in (10, 20, 30, 40):
            plan = step(identity, rig, frame, left, live)
            assert not plan.joined and ids_of(plan, who) == {person: {i} for person, i in ids.items()}


def test_the_look_decides_between_two_ways_to_pair_boxes() -> None:
    """Two cameras at one height: the crossed pairs of boxes meet as well as the true ones."""
    rig = Rig(np.array([[4.0, 0.0, 1.6], [0.0, 4.0, 1.6]]))
    sightings, who = see(rig, {0: (1.0, 0.0), 1: (0.0, 1.0)})
    plan: IdentityPlan = step(RigIdentity(RigIdentityConfig()), rig, 0, sightings, [{}, {}])
    assert all(len(found) == 1 for found in ids_of(plan, who).values())


def test_a_stranger_at_the_place_of_someone_who_left_gets_a_new_id() -> None:
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.3, 0.2)})
    first: int = ids_of(step(identity, rig, 0, sightings, [{} for _ in RING]), who)[0].pop()
    sightings, who = see(rig, {1: (0.3, 0.2)})
    assert ids_of(step(identity, rig, 10, sightings, [{} for _ in RING]), who)[1] != {first}


def test_a_spare_box_on_a_body_does_not_bring_someone_from_one_other_camera() -> None:
    """Only camera 0 sees person 1. Person 0 walks into that ray, and in camera 2 the detector gives person 0 two boxes."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    near: Float64[ndarray, "2"] = np.array([0.2, 0.1])
    away: Float64[ndarray, "2"] = near - RING[0, :2]
    behind: tuple[float, float] = tuple((near + 0.8 * away / np.linalg.norm(away)).tolist())
    hidden: set[tuple[int, int]] = {(0, 0), *((camera, 1) for camera in range(1, len(RING)))}
    sideways: Float64[ndarray, "2"] = np.array([-away[1], away[0]]) / np.linalg.norm(away)
    plan = IdentityPlan()
    for frame, aside in ((0, 1.6), (10, 1.6), (20, 0.0)):  # person 0 walks into the ray
        sightings, who = see(rig, {0: tuple((near + aside * sideways).tolist()), 1: behind}, hidden)
        live = [{i: sightings[row].box_xyxy for row, i in plan.assigned.items() if sightings[row].camera == camera} for camera in range(len(RING))]
        plan = step(identity, rig, frame, sightings, live)
    ids: dict[int, int] = {person: found.pop() for person, found in ids_of(plan, who).items()}
    assert ids[0] != ids[1]
    live = live_boxes(plan, sightings, len(RING))
    body: Sighting = next(s for s, person in zip(sightings, who, strict=True) if s.camera == 2 and person == 0)
    spare: Sighting = replace(body, box_xyxy=body.box_xyxy + np.array([6.0, 4.0, 2.0, -8.0], np.float32), score=0.5)
    spare = replace(spare, fan=rig.fan(2, spare.box_xyxy))
    plan = step(identity, rig, 30, [*sightings, spare], live)
    assert plan.assigned.get(len(sightings)) != ids[1]


def test_a_person_of_one_camera_is_known_at_once_when_two_more_cameras_agree() -> None:
    """Three rays in one point are no chance: the id goes to both cameras without a second look."""
    rig = Rig(RING[:3])
    identity = RigIdentity(RigIdentityConfig())
    alone, _ = see(rig, {0: (0.3, 0.4)}, hidden={(1, 0), (2, 0)})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{}, {}, {}]
    for tick in (0, 5):
        plan: IdentityPlan = step(identity, rig, tick, alone, live)
        live = live_boxes(plan, alone, 3)
    seen, _ = see(rig, {0: (0.3, 0.4)})
    assert set(step(identity, rig, 10, seen, live).assigned.values()) == {0} and list(identity.people) == [0]


def test_a_body_with_support_from_other_cameras_never_takes_an_id_of_one_camera() -> None:
    """Camera 0 alone sees a figure behind person 0. In camera 2 the mask of person 0 lies half beside the body, so the
    detector's box is free, tick after tick. It is still person 0: no old id and no new one."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    near: Float64[ndarray, "2"] = np.array([0.2, 0.1])
    away: Float64[ndarray, "2"] = (near - RING[0, :2]) / np.linalg.norm(near - RING[0, :2])
    people: dict[int, tuple[float, float]] = {0: tuple(near.tolist()), 1: tuple((near + 0.8 * away).tolist())}
    sightings, who = see(rig, people, {(0, 0), *((camera, 1) for camera in range(1, len(RING)))})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in RING]
    for frame in (0, 10):
        plan: IdentityPlan = step(identity, rig, frame, sightings, live)
        live = live_boxes(plan, sightings, len(RING))
    ids: dict[int, int] = {person: found.pop() for person, found in ids_of(plan, who).items()}
    row: int = next(i for i, s in enumerate(sightings) if s.camera == 2)
    x1, y1, x2, y2 = sightings[row].box_xyxy
    live[2] = {ids[0]: np.array([x1 + 0.6 * (x2 - x1), y1, x2 + 0.6 * (x2 - x1), y2], np.float32)}
    for frame in (20, 30, 40, 50):
        plan = step(identity, rig, frame, sightings, live)
        assert plan.assigned.get(row) in (None, ids[0]) and set(identity.people) == set(ids.values())


def test_a_half_hidden_person_of_one_camera_does_not_get_a_second_id() -> None:
    """Somebody walks in front: the detector's box covers less than half of the mask, twice in a row."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, _ = see(rig, {0: (0.3, 0.4)}, {(camera, 0) for camera in range(1, len(RING))})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in RING]
    for frame in (0, 10):
        plan: IdentityPlan = step(identity, rig, frame, sightings, live)
        live = live_boxes(plan, sightings, len(RING))
    x1, y1, x2, y2 = sightings[0].box_xyxy
    upper: Float32[ndarray, "4"] = np.array([x1, y1, x2, y1 + 0.45 * (y2 - y1)], np.float32)
    part: Sighting = replace(sightings[0], box_xyxy=upper, fan=rig.fan(0, upper))
    for frame in (20, 30, 40):
        step(identity, rig, frame, [part], live)
    assert list(identity.people) == [0]


def test_a_known_number_of_people_allows_no_further_id() -> None:
    """Two people, then a third body in all cameras and a figure in one: with two people known, neither gets an id."""
    rig = Rig(RING)
    pair: dict[int, tuple[float, float]] = {0: (0.0, 0.8), 1: (0.0, -0.8)}
    sightings, who = see(rig, pair)
    more, others = see(rig, {**pair, 2: (1.4, 0.0), 3: (-1.0, 2.4)}, {(camera, 3) for camera in range(1, len(RING))})
    for known, ids in ((2, 2), (3, 3), (None, 4)):
        identity = RigIdentity(RigIdentityConfig(people=known))
        plan: IdentityPlan = step(identity, rig, 0, sightings, [{} for _ in RING])
        truth: dict[int, set[int]] = ids_of(plan, who)
        for frame in (10, 20, 30):
            live = live_boxes(plan, sightings if frame == 10 else more, len(RING))
            plan = step(identity, rig, frame, more, live)
            assert all(plan.assigned[row] in identity.people for row in plan.assigned)
        assert set(identity.surplus) == ({*range(len(RING))} if known == 2 else {0} if known == 3 else set())
        assert len(identity.people) == ids and {p: ids_of(plan, others)[p] for p in (0, 1)} == truth


def test_a_known_person_may_come_back_when_the_number_is_reached() -> None:
    """The limit is on new ids only."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig(people=2))
    both, who = see(rig, {0: (0.5, 0.0), 1: (-0.8, 0.0)})
    plan: IdentityPlan = step(identity, rig, 0, both, [{} for _ in RING])
    truth: dict[int, set[int]] = ids_of(plan, who)
    alone, _ = see(rig, {1: (-0.8, 0.0)})
    plan = step(identity, rig, 10, alone, live_boxes(plan, both, len(RING)))
    assert ids_of(step(identity, rig, 20, both, live_boxes(plan, alone, len(RING))), who) == truth


def test_two_different_bodies_on_one_ray_do_not_confirm_each_other() -> None:
    """Camera 0 holds a person. On two passes camera 1 sees somebody else each time, both near that ray."""
    rig = Rig(RING[:2])
    identity = RigIdentity(RigIdentityConfig())
    alone, _ = see(rig, {0: (0.3, 0.4)}, {(1, 0)})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{}, {}]
    for frame in (0, 10):
        plan: IdentityPlan = step(identity, rig, frame, alone, live)
        live = live_boxes(plan, alone, 2)
    away: Float64[ndarray, "2"] = np.array([0.3, 0.4]) - RING[0, :2]
    for frame, along in ((20, 0.0), (30, -1.4)):
        x, y = (np.array([0.3, 0.4]) + along * away / np.linalg.norm(away)).tolist()
        other, _ = see(rig, {1: (x, y)}, {(0, 1)})
        plan = step(identity, rig, frame, [*alone, *other], live)
        assert plan.assigned.get(1) != 0


def test_several_extra_people_on_one_pass_count_once() -> None:
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig(people=1))
    sightings, _ = see(rig, {0: (0.0, 0.0), 1: (2.0, 0.0), 2: (0.0, 2.0), 3: (-2.0, 0.0)})
    step(identity, rig, 0, sightings, [{} for _ in RING])
    assert {s.passes for s in identity.surplus.values()} == {1}


def test_a_join_never_brings_two_people_together_who_stood_side_by_side() -> None:
    """Id 0 could join id 1 or id 2 on the same pass, but those two were once seen side by side: only one of them can be id 0."""
    rig = Rig(RING[:3])
    identity = RigIdentity(RigIdentityConfig())
    sightings, _ = see(rig, {0: (0.3, 0.0)})
    live = [{camera: sightings[camera].box_xyxy} for camera in range(3)]
    assert [identity._add(0, None) for _ in range(3)] == [0, 1, 2]
    identity._apart, identity._join_votes = {(1, 2)}, {(0, 1): 1, (0, 2): 1}
    plan: IdentityPlan = step(identity, rig, 10, sightings, live)
    assert plan.joined == {1: 0} and set(identity.people) == {0, 2}


@pytest.mark.parametrize("people", [0, -1])
def test_a_number_of_people_below_one_is_refused(people: int) -> None:
    """With 0 nobody would ever get an id."""
    with pytest.raises(ValueError, match="1 or more"):
        RigIdentityConfig(people=people)
