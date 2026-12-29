"""Masks from a people_masks layer: one id image per frame, and the people that the user chooses."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import rerun as rr
import torch
from jaxtyping import UInt8
from numpy import ndarray
from simplecv.segmentation_media import encode_segmentation_png, log_encoded_segmentation_images

from h3_edit.people import PeopleMasks, blob_of, read_people

CAMERA: str = "rig_01/cam_00"


@pytest.fixture
def layer(tmp_path: Path) -> Path:
    """Frames 4 to 8 of a clip: person_0 at the left in all, person_1 at the right from frame 6."""
    blobs: list[bytes] = []
    for frame in range(4, 9):
        image: UInt8[ndarray, "20 40"] = np.zeros((20, 40), np.uint8)
        image[5:15, frame : frame + 10] = 1
        if frame >= 6:
            image[5:15, 25:35] = 2
        blobs.append(encode_segmentation_png(image))
    path: Path = tmp_path / "layer.rrd"
    with rr.RecordingStream("test", recording_id="clip") as recording:
        recording.save(path)
        entity: str = f"/world/{CAMERA}/pinhole/pred/multiview_people/segmentation"
        log_encoded_segmentation_images(recording, entity, blobs, indexes=[rr.TimeColumn("frame_index", sequence=range(4, 9))])
    return path


def test_one_person_and_the_others(layer: Path) -> None:
    masks: PeopleMasks = read_people(layer, CAMERA, [0], first=4, count=5)
    assert masks.people == [0, 1]
    assert masks.chosen.shape == (5, 20, 40) and masks.chosen.sum(dim=(1, 2)).tolist() == [100] * 5
    assert masks.others.sum(dim=(1, 2)).tolist() == [0, 0, 100, 100, 100]
    assert masks.chosen[2, 5:15, 6:16].all()


def test_all_people(layer: Path) -> None:
    masks: PeopleMasks = read_people(layer, CAMERA, None, first=4, count=5)
    assert masks.chosen.sum(dim=(1, 2)).tolist() == [100, 100, 200, 200, 200] and not masks.others.any()
    assert masks.chosen.dtype == torch.bool


def test_mistakes_are_said_in_words(layer: Path) -> None:
    with pytest.raises(ValueError, match="person 7.*0, 1"):
        read_people(layer, CAMERA, [7], first=4, count=5)
    with pytest.raises(ValueError, match="not segmented.*0 to 3"):
        read_people(layer, CAMERA, [0], first=0, count=5)
    with pytest.raises(ValueError, match="rig_01/cam_09.*rig_01/cam_00"):
        read_people(layer, "rig_01/cam_09", [0], first=4, count=5)


@pytest.mark.parametrize("empty", [[], [None], [[]]])
def test_a_frame_that_was_not_segmented_is_not_an_empty_one(empty: list[list[int] | None]) -> None:
    """The layer marks the frames after the end of a run with a null: nobody looked there."""
    cells: pa.ChunkedArray = pa.chunked_array([pa.array([[[1, 2]], empty, None, [[1, 2]]], type=pa.list_(pa.list_(pa.uint8())))])
    assert [blob_of(cell) for cell in cells] == [b"\x01\x02", None, None, b"\x01\x02"]


def test_the_end_of_a_run(tmp_path: Path) -> None:
    path: Path = tmp_path / "short.rrd"
    entity: str = f"/world/{CAMERA}/pinhole/pred/multiview_people/segmentation"
    blob: bytes = encode_segmentation_png(np.ones((20, 40), np.uint8))
    with rr.RecordingStream("test", recording_id="clip") as recording:
        recording.save(path)
        log_encoded_segmentation_images(recording, entity, [blob] * 3, indexes=[rr.TimeColumn("frame_index", sequence=range(3))])
        blob_type: rr.ComponentDescriptor = rr.ComponentDescriptor(
            "EncodedSegmentationImage:blob", archetype="rerun.archetypes.EncodedSegmentationImage", component_type="rerun.components.Blob"
        )
        end: rr.DescribedComponentBatch = rr.components.BlobBatch([]).described(blob_type)
        recording.send_columns(entity, indexes=[rr.TimeColumn("frame_index", sequence=[3])], columns=[end.partition([0])])
    assert read_people(path, CAMERA, None, first=0, count=3).chosen.all()
    with pytest.raises(ValueError, match="not segmented.*3 to 4"):
        read_people(path, CAMERA, None, first=0, count=5)
