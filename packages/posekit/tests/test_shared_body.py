"""Two ids on one body, told apart from two people in contact, on boxes alone."""

import numpy as np
import pytest
from jaxtyping import Float32
from numpy import ndarray

from posekit.multiview_people.shared_body import FrameBoxes, SharedBody, find_shared_bodies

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
    assert find_shared_bodies(frames) == [SharedBody(camera=1, person=2, extra=4, first=30, last=59)]


def test_two_people_in_contact_are_not_one_body() -> None:
    """They hug: the boxes coincide in two cameras, but every camera holds both."""
    frames: list[FrameBoxes] = [[{1: BODY, 2: beside(10)}, {1: BODY, 2: beside(10)}, {1: BODY, 2: APART}, {1: BODY, 2: APART}]] * 60
    assert find_shared_bodies(frames) == []


def test_the_later_id_is_the_extra_one_when_no_other_camera_holds_either() -> None:
    """A figure at the back that only one camera sees gets a second id."""
    frames: list[FrameBoxes] = [[{1: APART}, {1: APART}, {3: BODY, 4: beside(5)}]] * 40
    assert find_shared_bodies(frames) == [SharedBody(camera=2, person=3, extra=4, first=0, last=39)]


@pytest.mark.parametrize("cameras", [1, 2])
def test_without_two_other_cameras_nothing_can_be_said(cameras: int) -> None:
    """The other view of two people in contact may hide one of them."""
    assert find_shared_bodies([[{1: BODY, 2: beside(5)}, {1: BODY}][:cameras]] * 40) == []


def test_short_overlaps_are_ignored_and_gaps_are_bridged() -> None:
    """Somebody walks past a figure in six frames; elsewhere a flickering mask is one stretch, not many."""
    passing: list[FrameBoxes] = [[{1: beside(400 - 20 * f), 3: BODY}, {1: BODY}, {1: BODY}, {1: BODY}] for f in range(40)]
    assert find_shared_bodies(passing) == []
    flicker: list[FrameBoxes] = [[{1: BODY} | ({3: beside(5)} if f % 4 else {}), {1: BODY}, {1: BODY}, {1: BODY}] for f in range(40)]
    assert find_shared_bodies(flicker) == [SharedBody(camera=0, person=1, extra=3, first=1, last=39)]
