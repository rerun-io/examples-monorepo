"""Person ids from 3D positions over all cameras: pure numpy, simulated people on a ring rig."""

import numpy as np
from jaxtyping import Float32, Float64
from numpy import ndarray
from test_person_rays import RING, look_at

from posekit.multiview_people.rays import RayFan, box_fan
from posekit.multiview_people.rig_identity import IdentityPlan, RigIdentity, RigIdentityConfig, Sighting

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
    plan: IdentityPlan = RigIdentity(RigIdentityConfig()).update(0, sightings, [{} for _ in RING])
    ids = ids_of(plan, who)
    assert all(len(v) == 1 for v in ids.values()) and len(set.union(*ids.values())) == 3
    assert len(plan.assigned) == len(sightings)


def test_ids_hold_while_people_cross() -> None:
    """Two people walk through each other's places; every camera keeps their ids."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    live: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in RING]
    seen: dict[int, set[int]] = {}
    for step in range(21):
        x: float = -1.0 + 0.1 * step
        sightings, who = see(rig, {0: (x, 0.15), 1: (-x, -0.15)})
        plan: IdentityPlan = identity.update(step * 5, sightings, live)
        for person, ids in ids_of(plan, who).items():
            seen.setdefault(person, set()).update(ids)
        live = live_boxes(plan, sightings, len(RING))
    assert len(seen[0]) == len(seen[1]) == 1 and seen[0] != seen[1]


def test_masks_swapped_in_one_camera_are_swapped_back() -> None:
    """The mask tracker of one camera exchanged two people; the other cameras' positions put it right."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    people: dict[int, tuple[float, float]] = {0: (0.0, 0.6), 1: (0.0, -0.6)}
    sightings, who = see(rig, people)
    plan: IdentityPlan = identity.update(0, sightings, [{} for _ in RING])
    truth: dict[int, set[int]] = ids_of(plan, who)
    live = live_boxes(plan, sightings, len(RING))
    first, second = sorted(live[3])
    live[3] = {first: live[3][second], second: live[3][first]}
    plan = identity.update(5, sightings, live)
    assert ids_of(plan, who) == truth
    assert {(3, first), (3, second)} <= plan.restart


def test_a_person_who_enters_later_or_was_hidden_gets_a_mask_in_every_camera() -> None:
    """A known person that appears in a new camera keeps the id there; a new person gets a new one."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.5, 0.0)}, hidden={(4, 0)})
    plan: IdentityPlan = identity.update(0, sightings, [{} for _ in RING])
    known: int = ids_of(plan, who)[0].pop()
    sightings, who = see(rig, {0: (0.5, 0.1), 1: (-0.8, 0.0)})
    plan = identity.update(5, sightings, live_boxes(plan, *[see(rig, {0: (0.5, 0.0)}, hidden={(4, 0)})[0]], len(RING)))
    ids = ids_of(plan, who)
    assert ids[0] == {known} and len(ids[1]) == 1 and ids[1] != {known}
    assert len(plan.assigned) == 12


def test_a_person_who_comes_back_keeps_the_id() -> None:
    """After ten seconds away the place is stale: the look decides, with a clear margin to the others."""
    rig = Rig(RING)
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.5, 0.0), 1: (-0.8, 0.0)})
    plan: IdentityPlan = identity.update(0, sightings, [{} for _ in RING])
    truth: dict[int, set[int]] = ids_of(plan, who)
    alone, who_alone = see(rig, {1: (-0.8, 0.0)})
    for tick in range(5, 300, 5):
        plan = identity.update(tick, alone, live_boxes(plan, alone if tick > 5 else sightings, len(RING)))
        assert ids_of(plan, who_alone)[1] == truth[1]
    both, who_both = see(rig, {0: (1.5, 1.5), 1: (-0.8, 0.0)})
    plan = identity.update(300, both, live_boxes(plan, alone, len(RING)))
    assert ids_of(plan, who_both) == truth


def test_one_camera_keeps_ids_by_mask_and_look() -> None:
    """Without a second camera there is no 3D: the live masks carry the ids and a new box starts a person."""
    rig = Rig(RING[:1])
    identity = RigIdentity(RigIdentityConfig())
    sightings, who = see(rig, {0: (0.0, 0.9)})
    plan: IdentityPlan = identity.update(0, sightings, [{}])
    first: int = plan.assigned[0]
    live = live_boxes(plan, sightings, 1)
    sightings, who = see(rig, {0: (0.0, 1.0), 1: (0.0, -1.0)})
    plan = identity.update(5, sightings, live)
    ids = ids_of(plan, who)
    assert ids[0] == {first} and len(ids[1]) == 1 and ids[1] != {first}


def test_two_ids_of_one_person_are_joined() -> None:
    """Two cameras first see a person alone, each under its own id; when their rays meet the later id joins the first."""
    rig = Rig(RING[:3])
    identity = RigIdentity(RigIdentityConfig())
    sightings, _ = see(rig, {0: (0.3, 0.0)}, hidden={(1, 0), (2, 0)})
    live: list[dict[int, Float32[ndarray, "4"]]] = [{}, {}, {}]
    for tick in (0, 5, 10):
        plan: IdentityPlan = identity.update(tick, sightings, live)
        live = live_boxes(plan, sightings, 3)
    first: int = next(iter(live[0]))
    sightings, _ = see(rig, {0: (0.3, 0.0)})
    plan = identity.update(15, sightings, live)
    assert set(plan.assigned.values()) == {first} and len(plan.assigned) == 3
