"""The clip runner without models: synchronization, records and the final id table."""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png

from posekit.apis.multiview_people import MultiviewPeopleConfig, main
from posekit.multiview_people.clip import ClipSource, PeopleClip, check_synchronized, count_evidence, is_person, person_records
from posekit.multiview_people.layer import UNSURE, PersonRecord, segmentation_entity
from posekit.multiview_people.rig_identity import Surplus
from posekit.multiview_people.rig_tracker import Evidence, Pass
from posekit.multiview_people.second_look import Doubt
from posekit.multiview_people.shared_body import SharedBody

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


def test_masks_end_where_the_run_ends(tmp_path: Path) -> None:
    """A run over two of four frames: a latest-at reader finds no mask on the third, not the second frame's."""

    class Camera:
        name = "rig_01/cam_00"

    source: ClipSource = ClipSource.__new__(ClipSource)
    source.segment, source.cameras = "clip", [Camera()]  # type: ignore[list-item]
    source.clocks = {"video_time": (type("Stream", (), {"times": np.arange(4) * np.timedelta64(33, "ms")})(),)}  # type: ignore[dict-item]
    image = np.ones((8, 8), np.uint8)
    people = {0: PersonRecord(person=0, frames=2, cameras=("rig_01/cam_00",), confidence=0.9)}
    clip = PeopleClip(source, range(2), [[encode_segmentation_png(image)] * 2], {}, people, np.arange(256, dtype=np.uint8))
    saved: Path = clip.write(tmp_path / "clip.rrd")
    with rr.server.Server(datasets={"d": [str(saved)]}) as server:
        client = server.client()  # the reader needs it alive
        wanted = np.arange(4, dtype=np.int64) * 33_000_000
        view = client.get_dataset("d").filter_contents([segmentation_entity("rig_01/cam_00")])
        table = view.reader(index="video_time", using_index_values={"clip": wanted}, fill_latest_at=True).to_arrow_table()
    cells = table.sort_by("video_time").column(f"{segmentation_entity('rig_01/cam_00')}:EncodedSegmentationImage:blob").to_pylist()
    assert [bool(cell) for cell in cells] == [True, True, False, False]


def test_a_part_of_a_clip_is_not_registered(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="whole clip"):
        main(MultiviewPeopleConfig(output_dir=tmp_path, dataset="d", segment="s", end=30, register=True))


def test_two_ids_on_one_body_are_named_with_camera_and_frames() -> None:
    """The line names what the list of people shows, and counts frames of the video, not of the run."""

    class Camera:
        name = "rig_02/cam_00"

    source: ClipSource = ClipSource.__new__(ClipSource)
    source.cameras = [Camera()]  # type: ignore[list-item]
    people = {i: PersonRecord(person=i, frames=90, cameras=("rig_02/cam_00",), confidence=0.9) for i in (1, 4)}
    shared = [SharedBody(camera=0, person=1, extra=4, first=90, last=171)]
    clip = PeopleClip(source, range(400, 600), [[]], {}, people, np.arange(256, dtype=np.uint8), shared=shared)
    assert clip.warnings == ["person_04 covers the same body as person_01 in rig_02/cam_00, frames 490 to 571"]


def test_a_moved_stretch_changes_only_its_camera_and_frames() -> None:
    """Person 4 slid onto person 1 in the second camera; elsewhere person 4 stays."""
    source: ClipSource = ClipSource.__new__(ClipSource)
    moved = [SharedBody(camera=1, person=1, extra=4, first=2, last=3)]
    clip = PeopleClip(source, range(5), [[], []], {}, {}, np.arange(256, dtype=np.uint8), moved=moved)
    assert [int(clip.table_at(1, row)[5]) for row in range(5)] == [5, 5, 2, 2, 5]
    assert int(clip.table_at(0, 2)[5]) == 5 and int(clip.table_at(1, 2)[2]) == 2


def test_people_beyond_the_given_number_are_named_not_dropped_in_silence() -> None:
    class Camera:
        def __init__(self, name: str) -> None:
            self.name = name

    source: ClipSource = ClipSource.__new__(ClipSource)
    source.cameras = [Camera("rig_01/cam_00"), Camera("rig_03/cam_00"), Camera("rig_04/cam_00")]  # type: ignore[list-item]
    clip = PeopleClip(source, range(5, 90), [[], [], []], {}, {}, np.arange(256, dtype=np.uint8), given=2, surplus={0: Surplus(40), 1: Surplus(10, passes=8)})
    assert clip.warnings == ["you said 2, but rig_03/cam_00 sees what looks like another person from frame 15 on, without a mask"]
    clip.surplus[2] = Surplus(0, passes=9)
    assert len(clip.warnings) == 1 and "the number 2 is too low: 2 of 3 cameras" in clip.warnings[0]


def test_a_crowd_gets_one_line_not_a_list() -> None:
    source: ClipSource = ClipSource.__new__(ClipSource)
    source.cameras = []
    clip = PeopleClip(source, range(9), [], {}, {}, np.arange(256, dtype=np.uint8), doubts=[Doubt(0, 8, tuple(range(8)))], crowded=True)
    assert clip.warnings == ["more than 6 people at once: ids were not checked, and people who meet can have each other's id"]


def test_a_second_look_renames_single_images_and_marks_frames_in_the_file(tmp_path: Path) -> None:
    """In the last two frames the two people got each other's id; frames 1 and 2 are not certain."""

    class Camera:
        name = "rig_01/cam_00"

    source: ClipSource = ClipSource.__new__(ClipSource)
    source.segment, source.cameras = "clip", [Camera()]  # type: ignore[list-item]
    source.clocks = {"video_time": (type("Stream", (), {"times": np.arange(4) * np.timedelta64(33, "ms")})(),)}  # type: ignore[dict-item]
    image = np.array([[1, 2, 0]], np.uint8)
    people = {i: PersonRecord(person=i, frames=4, cameras=("rig_01/cam_00",), confidence=0.9) for i in (0, 1)}
    clip = PeopleClip(source, range(4), [[encode_segmentation_png(image)] * 4], {}, people, np.arange(256, dtype=np.uint8))
    clip.names, clip.doubts = {(0, row): {0: 1, 1: 0} for row in (2, 3)}, [Doubt(1, 2, (0, 1))]
    assert clip.warnings == ["people overlap in frames 1 to 2, look at their ids there: person_00, person_01"]
    saved: Path = clip.write(tmp_path / "clip.rrd", without=[1])
    with rr.server.Server(datasets={"d": [str(saved)]}) as server:
        client = server.client()  # the reader needs it alive
        table = client.get_dataset("d").reader(index="video_time").to_arrow_table().sort_by("video_time")
    cells = table.column(f"{segmentation_entity('rig_01/cam_00')}:EncodedSegmentationImage:blob").to_pylist()
    assert [decode_segmentation_png(bytes(cell[0])).tolist() for cell in cells] == [[[1, 0, 0]]] * 2 + [[[0, 1, 0]]] * 2
    assert [cell[0] for cell in table.column(f"{UNSURE}:Scalars:scalars").to_pylist()] == [0.0, 2.0, 2.0, 0.0]


def test_the_file_counts_everybody_who_is_unsure() -> None:
    """Two doubts at once, and two ids on one body that no doubt covers."""
    source: ClipSource = ClipSource.__new__(ClipSource)
    clip = PeopleClip(source, range(6), [], {}, {}, np.arange(256, dtype=np.uint8), doubts=[Doubt(0, 2, (0, 1)), Doubt(2, 3, (2, 3))])
    clip.shared = [SharedBody(camera=0, person=0, extra=4, first=4, last=4)]
    assert clip.unsure.tolist() == [2, 2, 4, 2, 2, 0]


def test_evidence_follows_the_final_ids() -> None:
    """Person 1 was detected in two cameras; the masks of the second one turned out to be person 0."""
    passes = [Pass(0, 0, 0, 0.9), Pass(0, 1, 0, 0.9), Pass(0, 0, 1, 0.8), Pass(0, 2, 1, 0.7), Pass(10, 0, 1, None)]
    evidence = count_evidence(passes, lambda camera, _row, person: 0 if (camera, person) == (2, 1) else person)
    assert evidence[0].cameras == {0, 1, 2} and evidence[1].cameras == {0}
    assert (evidence[1].chances, evidence[1].hits, evidence[1].score_sum) == (2, 1, 0.8)
