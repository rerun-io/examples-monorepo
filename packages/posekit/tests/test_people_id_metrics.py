"""Scores of person id images against reference id images (synthetic squares, no model)."""

import numpy as np
import pytest
from jaxtyping import UInt8
from numpy import ndarray

from posekit.eval.people_id_metrics import PeopleIdScores, score_people_ids


def _image(*squares: tuple[int, int]) -> UInt8[ndarray, "20 60"]:
    """A 20 x 60 id image with a 10 x 10 square per ``(id, left edge)``."""
    image: UInt8[ndarray, "20 60"] = np.zeros((20, 60), np.uint8)
    for person, left in squares:
        image[5:15, left : left + 10] = person
    return image


def _score(predicted: list[list[ndarray]], reference: list[list[ndarray]]) -> PeopleIdScores:
    """Score ``[camera][frame]`` lists of id images."""
    return score_people_ids(np.stack([np.stack(c) for c in predicted]), np.stack([np.stack(c) for c in reference]), min_area_px=20)


def test_same_people_under_other_numbers_are_perfect() -> None:
    """The numbers of the ids carry no meaning: only their consistency counts."""
    reference = [[_image((1, 0), (2, 30))] * 3] * 2
    predicted = [[_image((7, 0), (3, 30))] * 3] * 2
    scores: PeopleIdScores = _score(predicted, reference)
    assert scores.mean_iou == 1.0
    assert (scores.missed, scores.wrong_id, scores.switches, scores.camera_disagreements) == (0, 0, 0, 0)
    assert scores.observations == 12


def test_a_swap_over_time_is_two_switches() -> None:
    """Two people who exchange ids at frame 2 give one switch each, and the later frames hold the wrong ids."""
    reference = [[_image((1, 0), (2, 30))] * 5]
    predicted = [[_image((1, 0), (2, 30))] * 3 + [_image((2, 0), (1, 30))] * 2]
    scores: PeopleIdScores = _score(predicted, reference)
    assert scores.switches == 2
    assert scores.wrong_id == 4
    assert scores.camera_disagreements == 0


def test_ids_swapped_in_one_camera_disagree_with_the_others() -> None:
    """A camera whose ids are swapped the whole time has no switch over time but disagrees with the other cameras."""
    good, bad = _image((1, 0), (2, 30)), _image((2, 0), (1, 30))
    scores: PeopleIdScores = _score([[good] * 4, [good] * 4, [bad] * 4], [[good] * 4] * 3)
    assert scores.switches == 0
    assert scores.camera_disagreements == 8
    assert scores.wrong_id == 8


def test_a_person_without_a_mask_is_missed_and_scores_zero_iou() -> None:
    """A missed person counts in ``missed`` and lowers the mean IoU; it is no identity error."""
    reference = [[_image((1, 0), (2, 30))] * 2]
    predicted = [[_image((1, 0), (2, 30)), _image((1, 0))]]
    scores: PeopleIdScores = _score(predicted, reference)
    assert scores.missed == 1
    assert scores.wrong_id == 0
    assert scores.switches == 0
    assert scores.mean_iou == pytest.approx(0.75)


def test_unlabelled_people_are_counted_apart() -> None:
    """A predicted person that the reference does not hold (a bystander) is an extra id, not an error."""
    scores: PeopleIdScores = _score([[_image((1, 0), (5, 45))] * 2], [[_image((1, 0))] * 2])
    assert scores.extra_ids == 1
    assert (scores.missed, scores.wrong_id) == (0, 0)


def test_tiny_reference_regions_are_not_scored() -> None:
    """A reference person with fewer than ``min_area_px`` visible pixels is not an observation."""
    reference = _image((1, 0))
    reference[0, 50:55] = 2
    assert _score([[_image((1, 0))]], [[reference]]).observations == 1


def test_a_hidden_person_is_missed_not_the_person_in_front() -> None:
    """The reference shows a strip of person 2 where the prediction has only person 1 in front: missed, no wrong id."""
    reference = _image((1, 0))
    reference[5:15, 10:13] = 2
    predicted = _image((1, 0))
    predicted[5:15, 10:13] = 1
    scores: PeopleIdScores = _score([[predicted, _image((1, 0), (2, 30))]], [[reference, _image((1, 0), (2, 30))]])
    assert (scores.missed, scores.wrong_id) == (1, 0)


def test_a_barely_covered_person_is_missed_with_zero_iou_and_named() -> None:
    reference, predicted = np.zeros((1, 1, 4, 4), np.uint8), np.zeros((1, 1, 4, 4), np.uint8)
    reference[0, 0, 0, :4], predicted[0, 0, 0, 0] = 1, 1
    scores: PeopleIdScores = score_people_ids(predicted, reference, min_area_px=1)
    assert (scores.missed, scores.mean_iou, scores.missed_at) == (1, 0.0, ((0, 0, 1, 4),))


def test_an_id_goes_to_the_person_it_covers_enough() -> None:
    """29 of 100 pixels of one person and all 20 of another: the second is found, only the first is missed."""
    reference, predicted = np.zeros((1, 1, 1, 200), np.uint8), np.zeros((1, 1, 1, 200), np.uint8)
    reference[..., :100], reference[..., 100:120] = 1, 2
    predicted[..., 71:120] = 5
    scores: PeopleIdScores = score_people_ids(predicted, reference, min_area_px=1)
    assert scores.missed_at == ((0, 0, 1, 100),)


def test_extra_ids_are_counted_not_numbered() -> None:
    predicted = np.zeros((1, 1, 4, 4), np.uint8)
    predicted[..., 0] = 9
    assert score_people_ids(predicted, np.zeros_like(predicted), min_area_px=1).extra_ids == 1
