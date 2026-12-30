"""A second look at the ids of a finished clip: simulated people on a ring rig, no model."""

import numpy as np
import pytest
from jaxtyping import Float32
from numpy import ndarray
from test_person_rays import RING
from test_rig_identity import Rig, look

from posekit.multiview_people.second_look import LookSample, MaskView, SecondLook, _runs, look_again

Path2D = dict[int, tuple[float, float]]


def film(where: list[Path2D], ids: list[dict[int, int]], *, same_look: bool = False) -> tuple[list[list[dict[int, MaskView]]], list[LookSample]]:
    """Masks and looks of a clip: ``where[f][person]`` is a place, ``ids[f][person]`` the id its masks have."""
    rig = Rig(RING[:4])
    frames: list[list[dict[int, MaskView]]] = []
    looks: list[LookSample] = []
    for f, (people, named) in enumerate(zip(where, ids, strict=True)):
        views: list[dict[int, MaskView]] = [{} for _ in range(4)]
        for camera in range(4):
            for person, xy in people.items():
                box: Float32[ndarray, "4"] = rig.box(camera, xy)
                views[camera][named[person]] = MaskView(box, rig.fan(camera, box))
                if f % 10 == 0:
                    looks.append(LookSample(f, camera, named[person], look(0 if same_look else person)))
        frames.append(views)
    return frames, looks


def final_id(result: SecondLook, frame: int, camera: int, mask: int) -> int:
    return result.names.get((frame, camera, mask), mask)


def passing(frames: int, middle: int) -> list[Path2D]:
    """Two people walk past each other, 0.3 m apart in the middle, 4 cm a frame."""
    return [{0: (0.04 * (f - middle), 0.15), 1: (-0.04 * (f - middle), -0.15)} for f in range(frames)]


def test_ids_exchanged_at_a_crossing_are_put_right() -> None:
    """Every camera gives both people the other's id after they pass."""
    where: list[Path2D] = passing(120, 60)
    ids: list[dict[int, int]] = [{0: 0, 1: 1} if f < 60 else {0: 1, 1: 0} for f in range(120)]
    result: SecondLook = look_again(*film(where, ids))
    for f in (*range(40), *range(80, 120)):
        assert all(final_id(result, f, camera, ids[f][person]) == person for camera in range(4) for person in (0, 1)), f


def test_a_third_id_that_took_over_a_person_goes_back() -> None:
    where: list[Path2D] = passing(120, 60)
    ids: list[dict[int, int]] = [{0: 0, 1: 1} if f < 60 else {0: 0, 1: 5} for f in range(120)]
    result: SecondLook = look_again(*film(where, ids))
    assert all(final_id(result, f, camera, 5) == 1 for f in range(80, 120) for camera in range(4))


def test_clear_ids_stay_and_nothing_is_marked() -> None:
    where: list[Path2D] = [{0: (1.0, 0.0), 1: (-1.0, 0.01 * f)} for f in range(100)]
    result: SecondLook = look_again(*film(where, [{0: 3, 1: 7}] * 100))
    assert not result.names and not result.doubts


def test_a_doubt_is_marked_and_nothing_is_renamed() -> None:
    """Two people in the same clothes stand together for four seconds and walk off: neither look nor speed tells them apart, and
    the cameras disagree about who left on which side."""
    where: list[Path2D] = []
    for f in range(240):
        apart: float = max(0.1, 0.1 + 0.04 * max(40 - f, f - 200))
        where.append({0: (apart, 0.0), 1: (-apart, 0.0)})
    frames, looks = film(where, [{0: 0, 1: 1}] * 240, same_look=True)
    for f in range(200, 240):
        for camera in (0, 1):
            frames[f][camera] = {0: frames[f][camera][1], 1: frames[f][camera][0]}
    result: SecondLook = look_again(frames, looks)
    assert not result.names
    marked: set[int] = {f for doubt in result.doubts for f in range(doubt.first, doubt.last + 1)}
    assert set(range(60, 180)) <= marked and marked >= set(range(225, 235)) and not marked & set(range(20))
    assert result.doubts[0].people == (0, 1)


def test_two_masks_that_meet_by_chance_are_no_third_person() -> None:
    """A figure that only camera 3 sees, on the ray where camera 0's mask of person 0 passes."""
    where: list[Path2D] = [{0: (1.0, 0.0), 1: (-1.0, 0.0)} for _ in range(60)]
    frames, looks = film(where, [{0: 0, 1: 1}] * 60)
    rig = Rig(RING[:4])
    figure: Float32[ndarray, "4"] = rig.box(3, (1.6, 0.6))
    for cameras in frames:
        cameras[3][9] = MaskView(figure, rig.fan(3, figure))
    result: SecondLook = look_again(frames, looks)
    assert not result.names and not result.doubts


def test_a_crowd_that_is_not_compared_is_marked_as_a_whole() -> None:
    circle: Path2D = {n: (2.0 * float(np.cos(n * 0.9)), 2.0 * float(np.sin(n * 0.9))) for n in range(7)}
    result: SecondLook = look_again(*film([circle] * 40, [{n: n for n in range(7)}] * 40))
    assert not result.names and result.crowded and [(d.first, d.last) for d in result.doubts] == [(0, 39)]


def test_people_who_were_out_of_view_come_back_as_themselves() -> None:
    """Nobody is seen for 20 frames: no new id, and nobody is counted twice."""
    where: list[Path2D] = [{0: (1.0, 0.0), 1: (-1.0, 0.0)} if not 25 <= f < 45 else {} for f in range(70)]
    result: SecondLook = look_again(*film(where, [{0: 4, 1: 7}] * 70))
    assert not result.names and not result.crowded


def test_place_alone_never_exchanges_two_people() -> None:
    """Same clothes, out of view for half a second, back on opposite sides; the masks still know them. Unclear, so nothing moves."""
    where: list[Path2D] = [
        {0: (1.0, 0.0), 1: (-1.0, 0.0)} if f < 40 else {} if f < 55 else {0: (-1.0, 0.0), 1: (1.0, 0.0)} for f in range(105)
    ]
    result: SecondLook = look_again(*film(where, [{0: 0, 1: 1}] * 105, same_look=True))
    assert not result.names
    assert any(doubt.people == (0, 1) and doubt.last - doubt.first >= 30 for doubt in result.doubts)


@pytest.mark.parametrize("clear", [40, 80], ids=["too little to see before and after", "enough to see"])
def test_a_doubtful_contact_keeps_its_masks_even_between_two_clear_parts(clear: int) -> None:
    """Every camera exchanges the ids in the middle of a long contact. No doubtful frame is touched; the clear part after the
    contact is put right when it is long enough, else it is in doubt as well."""
    end: int = clear + 160 + clear
    where: list[Path2D] = []
    for f in range(end):
        apart: float = min(1.5, max(0.1, 0.1 + 0.04 * max(clear - f, f - clear - 160)))
        where.append({0: (apart, 0.0), 1: (-apart, 0.0)})
    ids: list[dict[int, int]] = [{0: 5, 1: 1} if f < end // 2 else {0: 1, 1: 5} for f in range(end)]
    result: SecondLook = look_again(*film(where, ids))
    marked: set[int] = {f for doubt in result.doubts for f in range(doubt.first, doubt.last + 1)}
    assert set(range(clear, clear + 160)) <= marked and not {f for f, _, _ in result.names} & marked
    same: bool = all(final_id(result, 0, c, ids[0][n]) == final_id(result, end - 1, c, ids[-1][n]) for c in range(4) for n in (0, 1))
    assert same if clear == 80 else end - 1 in marked


def test_two_sightings_far_apart_say_nothing_about_the_frames_between() -> None:
    assert _runs({0: 2, 9: 2}) == []
    assert _runs({0: 2, 1: 2, 2: 2, 12: 2, 13: 2, 14: 2}) == [(0, 2, 2), (12, 14, 2)]
    assert _runs({0: 2, 1: 2, 2: 2, 3: 9, 4: 2, 5: 2, 6: 2}) == [(0, 6, 2)]


def test_a_short_clip_of_a_crowd_is_a_crowd_and_a_given_number_does_not_hide_it() -> None:
    circle: Path2D = {n: (2.0 * float(np.cos(n * 0.9)), 2.0 * float(np.sin(n * 0.9))) for n in range(7)}
    frames, looks = film([circle] * 10, [{n: n for n in range(7)}] * 10)
    assert look_again(frames, looks).crowded and look_again(frames, looks, people=2).crowded


def test_a_doubt_about_one_person_names_who_it_may_be() -> None:
    """Two people in the same clothes leave; one comes back somewhere else, and the cameras disagree about who."""
    where: list[Path2D] = [{0: (1.0, 0.0), 1: (-1.0, 0.0)}] * 100 + [{}] * 60 + [{0: (0.0, 1.5)}] * 60
    ids: list[dict[int, int]] = [{0: 3, 1: 7}] * 100 + [{}] * 60 + [{0: 3}] * 60
    frames, looks = film(where, ids, same_look=True)
    for f in range(160, 220):
        for camera in (0, 1):
            frames[f][camera] = {7: frames[f][camera][3]}
    result: SecondLook = look_again(frames, [sample for sample in looks if sample.frame < 160])
    assert not result.names
    assert [doubt.people for doubt in result.doubts if doubt.last >= 165] == [(3, 7)]
