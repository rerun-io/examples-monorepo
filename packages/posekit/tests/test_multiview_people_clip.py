"""The clip runner without models: synchronization, records and the final id table."""

import numpy as np
import pytest

from posekit.multiview_people.clip import check_synchronized, is_person, person_records
from posekit.multiview_people.rig_tracker import Evidence

FRAME_NS: int = 33_333_333


def test_cameras_half_a_frame_apart_are_refused() -> None:
    """A small jitter passes; a camera that starts a frame later does not."""
    times = np.arange(50, dtype=np.int64) * FRAME_NS
    check_synchronized(["a", "b"], [times, times + 2_000_000])
    with pytest.raises(ValueError, match="b is up to 33 ms away from a"):
        check_synchronized(["a", "b"], [times, times + FRAME_NS])


def test_confidence_is_halved_for_a_person_of_one_camera() -> None:
    """The detector supports both people alike; no second camera confirms the second one."""
    evidence = {0: Evidence(chances=10, hits=10, score_sum=9.0, cameras={0, 1}), 1: Evidence(chances=10, hits=10, score_sum=9.0, cameras={1})}
    records = person_records(evidence, {0: 100, 1: 90}, ["rig_01/cam_00", "rig_02/cam_00"])
    assert (records[0].confidence, records[1].confidence) == (0.9, 0.45)
    assert records[1].cameras == ("rig_02/cam_00",) and records[0].frames == 100
    assert person_records({0: Evidence(chances=10, hits=10, score_sum=9.0, cameras={0})}, {}, ["rig_01/cam_00"])[0].confidence == 0.9


@pytest.mark.parametrize(
    ("support", "cameras", "expected"),
    [(0.77, 4, True), (0.7, 1, True), (0.51, 1, False), (0.42, 1, False), (0.4, 3, True), (0.19, 2, False)],
    ids=["person", "person whom one camera sees", "mannequin", "camera operator whose face is hidden", "person hidden much of the time", "loose legs"],
)
def test_the_detector_must_support_a_person_over_the_clip(support: float, cameras: int, expected: bool) -> None:
    """Measured supports of the YOLO detector; a person is asked for more when no second camera confirms it.

    The operator is a real person with the support of a mannequin: the rule may only mark an id, never remove it.
    """
    assert is_person(Evidence(chances=40, hits=40, score_sum=support * 40, cameras=set(range(cameras)))) is expected
