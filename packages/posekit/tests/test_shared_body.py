"""Two ids on one body, told apart from two people in contact, on boxes alone."""

import numpy as np
import pytest
from jaxtyping import Float32
from numpy import ndarray

from posekit.multiview_people.shared_body import FrameBoxes, Repairs, SharedBody, find_shared_bodies, plan_repairs

BODY: Float32[ndarray, "4"] = np.array([100, 100, 200, 400], np.float32)
APART: Float32[ndarray, "4"] = np.array([500, 100, 600, 400], np.float32)


def beside(px: float) -> Float32[ndarray, "4"]:
    """A box of the same size, moved sideways."""
    return BODY + np.array([px, 0, px, 0], np.float32)


def test_an_id_that_one_other_camera_holds_shares_a_body() -> None:
    """Person 4 stands alone in camera 3 and also lies on person 2 in camera 1 from frame 30 on."""
    frames: list[FrameBoxes] = [
        [{2: APART}, {2: BODY} | ({4: beside(10)} if f >= 30 else {}), {2: BODY, 4: APART}, {2: BODY}] for f in range(60)
    ]
    assert find_shared_bodies(frames) == [SharedBody(camera=1, person=2, extra=4, first=30, last=59, frames=30)]


def test_two_people_in_contact_are_not_one_body() -> None:
    """They hug: the boxes coincide in two cameras, but every camera holds both."""
    frames: list[FrameBoxes] = [[{1: BODY, 2: beside(10)}, {1: BODY, 2: beside(10)}, {1: BODY, 2: APART}, {1: BODY, 2: APART}]] * 60
    assert find_shared_bodies(frames) == []


def test_the_later_id_is_the_extra_one_when_no_other_camera_holds_either() -> None:
    """A figure at the back that only one camera sees gets a second id."""
    frames: list[FrameBoxes] = [[{1: APART}, {1: APART}, {3: BODY, 4: beside(5)}]] * 40
    assert find_shared_bodies(frames) == [SharedBody(camera=2, person=3, extra=4, first=0, last=39, frames=40)]


@pytest.mark.parametrize("cameras", [1, 2])
def test_without_two_other_cameras_nothing_can_be_said(cameras: int) -> None:
    """The other view of two people in contact may hide one of them."""
    assert find_shared_bodies([[{1: BODY, 2: beside(5)}, {1: BODY}][:cameras]] * 40) == []


def test_short_overlaps_are_ignored_and_gaps_are_bridged() -> None:
    """Somebody walks past a figure in six frames; elsewhere a flickering mask is one stretch, not many."""
    passing: list[FrameBoxes] = [[{1: beside(400 - 20 * f), 3: BODY}, {1: BODY}, {1: BODY}, {1: BODY}] for f in range(40)]
    assert find_shared_bodies(passing) == []
    flicker: list[FrameBoxes] = [[{1: BODY} | ({3: beside(5)} if f % 4 else {}), {1: BODY}, {1: BODY}, {1: BODY}] for f in range(40)]
    assert find_shared_bodies(flicker) == [SharedBody(camera=0, person=1, extra=3, first=1, last=39, frames=30)]


def test_an_id_of_one_camera_that_mostly_shares_a_body_is_that_person() -> None:
    """The carried person's head starts a second id; when both people stand again it covers the whole body."""
    head: Float32[ndarray, "4"] = np.array([100, 100, 150, 160], np.float32)
    frames: list[FrameBoxes] = [[{1: BODY}, {1: BODY}, {1: BODY, 5: head if f < 40 else beside(5)}] for f in range(100)]
    repairs: Repairs = plan_repairs(frames)
    assert repairs == Repairs(joined={5: 1}, moved=[], open=[])


def test_a_mask_that_slides_onto_a_passer_by_is_moved_for_those_frames_only() -> None:
    """A mannequin that two cameras see keeps its id before and elsewhere."""
    frames: list[FrameBoxes] = [[{2: BODY}, {2: BODY}, {2: BODY, 4: APART if f < 70 else beside(5)}, {4: APART}] for f in range(100)]
    assert plan_repairs(frames) == Repairs(joined={}, moved=[SharedBody(camera=2, person=2, extra=4, first=70, last=99, frames=30)], open=[])


def test_a_person_whom_three_cameras_once_held_is_never_merged() -> None:
    """Two real people hug where only one other camera still sees the second one: say so, change nothing."""
    frames: list[FrameBoxes] = [
        [{1: BODY, 2: APART if f < 30 else beside(5)}, {1: BODY, 2: APART}, {1: BODY} | ({2: APART} if f < 30 else {}), {1: BODY}] for f in range(60)
    ]
    assert plan_repairs(frames) == Repairs(joined={}, moved=[], open=[SharedBody(camera=0, person=1, extra=2, first=30, last=59, frames=30)])


def test_two_figures_without_support_are_left_alone() -> None:
    """Neither has a place in 3D, so nothing says whose body it is."""
    frames: list[FrameBoxes] = [[{3: APART if f < 70 else BODY, 4: beside(5)}, {1: BODY}, {1: BODY}] for f in range(100)]
    assert plan_repairs(frames) == Repairs(joined={}, moved=[], open=[SharedBody(camera=0, person=3, extra=4, first=70, last=99, frames=30)])


def test_people_who_are_apart_half_of_the_time_are_two() -> None:
    """One camera sees the second person; the boxes coincide on every other frame only."""
    frames: list[FrameBoxes] = [[{0: BODY, 1: beside(5) if f % 2 == 0 else APART}, {0: BODY}, {0: BODY}] for f in range(40)]
    repairs: Repairs = plan_repairs(frames)
    assert not repairs.joined and not repairs.moved and len(repairs.open) == 1
