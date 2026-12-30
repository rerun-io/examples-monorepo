"""3D person geometry from box rays: pure numpy, synthetic ring rig in metres."""

import numpy as np
from jaxtyping import Float64
from numpy import ndarray

from posekit.multiview_people.rays import RayFan, box_fan, fan_distance_m, group_rays, meeting_point


def look_at(position: Float64[ndarray, "3"], target: Float64[ndarray, "3"]) -> Float64[ndarray, "3 3"]:
    """``world_R_cam`` of an upright camera (x right, y down, z forward) in a z-up world."""
    forward: Float64[ndarray, "3"] = (target - position) / np.linalg.norm(target - position)
    right: Float64[ndarray, "3"] = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    return np.stack([right, np.cross(forward, right), forward], axis=1)


def person_fan(camera_xyz: Float64[ndarray, "3"], person_xyz: Float64[ndarray, "3"], lowest_m: float = -0.85) -> RayFan:
    """The fan of a 1.7 m person's box in one camera; ``lowest_m`` cuts the box from below (a person cut by the frame)."""
    offsets: Float64[ndarray, "k"] = np.linspace(0.85, lowest_m, 5)
    points: Float64[ndarray, "k 3"] = person_xyz + offsets[:, None] * np.array([0.0, 0.0, 1.0])
    rays: Float64[ndarray, "k 3"] = points - camera_xyz
    return RayFan(origin=camera_xyz, directions=rays / np.linalg.norm(rays, axis=1, keepdims=True))


RING: Float64[ndarray, "6 3"] = np.array([[4.0 * np.cos(a), 4.0 * np.sin(a), 1.6] for a in np.arange(6) * np.pi / 3])
ANNA: Float64[ndarray, "3"] = np.array([0.4, 0.1, 0.9])
BEN: Float64[ndarray, "3"] = np.array([-0.5, -0.3, 0.9])


def test_a_box_becomes_rays_through_its_midline() -> None:
    """A box in the image centre of a plain camera looks along the optical axis, from top to bottom."""
    fan: RayFan = box_fan(np.array([40.0, 20.0, 60.0, 80.0]), lambda uv: np.column_stack([(uv - 50.0) / 100.0, np.ones(len(uv))]), np.eye(4))
    assert np.allclose(fan.centre, [0.0, 0.0, 1.0])
    assert fan.directions[0, 1] < 0.0 < fan.directions[-1, 1]
    assert np.allclose(np.linalg.norm(fan.directions, axis=1), 1.0)


def test_rays_meet_at_the_person() -> None:
    """The centre rays of all cameras meet at the person; one bad camera does not move the point."""
    fans: list[RayFan] = [person_fan(c, ANNA) for c in RING[:5]] + [person_fan(RING[5], BEN)]
    point: Float64[ndarray, "3"] | None = meeting_point(fans)
    assert point is not None and np.linalg.norm(point - ANNA) < 0.1


def test_parallel_or_single_rays_have_no_meeting_point() -> None:
    """One ray, or rays from one place, fix no depth."""
    assert meeting_point([person_fan(RING[0], ANNA)]) is None
    assert meeting_point([person_fan(RING[0], ANNA), person_fan(RING[0], BEN)]) is None


def test_a_person_cut_by_the_frame_still_lies_in_the_fan() -> None:
    """Only the head and chest are visible: the box centre is too high, but the fan's distance stays below the gap to
    another person."""
    cut: RayFan = person_fan(RING[0], ANNA, lowest_m=0.2)
    assert fan_distance_m(cut, ANNA) < 0.35 < fan_distance_m(cut, BEN)


def test_a_point_behind_the_camera_is_infinitely_far() -> None:
    """A ray starts at its camera: the line behind it does not count."""
    assert fan_distance_m(person_fan(RING[0], ANNA), RING[0] + (RING[0] - ANNA)) == np.inf


def test_groups_join_the_cameras_that_see_one_person() -> None:
    """Boxes of two people in six cameras, in any order, give two groups with one box per camera each."""
    fans: list[RayFan] = []
    cameras: list[int] = []
    truth: list[str] = []
    for index, camera_xyz in enumerate(RING):
        pair: list[tuple[str, Float64[ndarray, "3"]]] = [("anna", ANNA), ("ben", BEN)]
        for name, person in pair if index % 2 else pair[::-1]:
            fans.append(person_fan(camera_xyz, person))
            cameras.append(index)
            truth.append(name)
    groups = group_rays(fans, cameras, max_distance_m=0.3)
    assert len(groups) == 2
    for group in groups:
        assert len({truth[row] for row in group.rows}) == 1
        assert len({cameras[row] for row in group.rows}) == len(group.rows) == 6
        assert group.position is not None


def test_a_person_seen_by_one_camera_is_its_own_group() -> None:
    """No second camera confirms the box: a group of one without a position, listed after the confirmed people."""
    fans: list[RayFan] = [person_fan(c, ANNA) for c in RING[:3]] + [person_fan(RING[0], np.array([-6.0, 5.0, 0.9]))]
    groups = group_rays(fans, [0, 1, 2, 0], max_distance_m=0.3)
    assert [sorted(group.rows) for group in groups] == [[0, 1, 2], [3]]
    assert groups[1].position is None
