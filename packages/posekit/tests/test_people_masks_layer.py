"""The people_masks layer: selection, renaming and a round trip through a private catalog."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from simplecv.catalog_layers import atomic_recording
from simplecv.segmentation_media import decode_segmentation_png, encode_segmentation_png

from posekit.multiview_people import layer


def _two_people() -> UInt8[ndarray, "20 40"]:
    """person_0 on the left, person_1 right beside it."""
    image: UInt8[ndarray, "20 40"] = np.zeros((20, 40), np.uint8)
    image[5:15, 5:15] = 1
    image[5:15, 15:25] = 2
    return image


def test_selection_takes_one_or_both() -> None:
    """Choose person 0, person 1 or both; an absent person adds nothing."""
    image = _two_people()
    assert np.array_equal(layer.select_people(image, [0]), image == 1)
    assert np.array_equal(layer.select_people(image, [0, 1]), image > 0)
    assert not layer.select_people(image, [7]).any()
    with pytest.raises(ValueError, match="0..254"):
        layer.select_people(image, [255])


def test_growth_stops_at_other_people() -> None:
    """The mask grows over the background, not into the person beside it, unless that is asked for."""
    image = _two_people()
    grown = layer.select_people(image, [0], grow_px=3)
    assert grown[10, 2] and not grown[10, 1] and not grown[image == 2].any()
    assert layer.select_people(image, [0], grow_px=3, protect_others=False)[10, 16]


def test_relabel_joins_and_drops_ids() -> None:
    """A table renames id 2 to 1 and removes id 3; an image without those ids keeps its bytes."""
    table: UInt8[ndarray, "256"] = np.arange(256, dtype=np.uint8)
    table[2], table[3] = 1, 0
    blob: bytes = encode_segmentation_png(np.array([[0, 1], [2, 3]], dtype=np.uint8))
    untouched: bytes = encode_segmentation_png(np.array([[0, 1]], dtype=np.uint8))
    with ThreadPoolExecutor(2) as pool:
        renamed: list[bytes] = layer.relabel_all([blob, untouched], [table, table], pool)
    assert decode_segmentation_png(renamed[0]).tolist() == [[0, 1], [1, 0]]
    assert renamed[1] == untouched


def test_colours_differ_between_people() -> None:
    """Twenty people, twenty colours."""
    assert len({layer.person_colour(person) for person in range(20)}) == 20


def test_layer_round_trip(tmp_path: Path) -> None:
    """The written file holds the id images on both clocks, the names, and the 3D track with a gap."""
    path: Path = tmp_path / "clip.rrd"
    blobs: list[bytes] = [encode_segmentation_png(_two_people())] * 3
    indexes = [rr.TimeColumn("frame_index", sequence=[4, 5, 6]), rr.TimeColumn("video_time", duration=np.arange(3) * np.timedelta64(33, "ms"))]
    positions = np.array([[0.0, 0.0, 1.0], [np.nan] * 3, [0.1, 0.0, 1.0]], dtype=np.float32)
    record = layer.PersonRecord(person=0, frames=3, cameras=("rig_01/cam_00",), confidence=0.9)
    with atomic_recording(path, application_id="posekit", recording_id="clip", send_properties=False, optimize=True) as recording:
        layer.log_people(recording, ["rig_01/cam_00"], [0, 1])
        layer.log_id_images(recording, "rig_01/cam_00", blobs, indexes)
        layer.log_positions(recording, 0, positions, indexes)
        layer.log_records(recording, {0: record})
    with rr.server.Server(datasets={"d": [str(path)]}) as server:
        dataset = server.client().get_dataset("d")
        entity: str = layer.segmentation_entity("rig_01/cam_00")
        table = dataset.reader(index="frame_index").to_arrow_table()
        cells = table.column(f"{entity}:EncodedSegmentationImage:blob").to_pylist()
        assert [decode_segmentation_png(bytes(cell[0])).max() for cell in cells] == [2, 2, 2]
        points = table.column(f"{layer.person_entity(0)}:Points3D:positions").to_pylist()
        assert [len(cell or []) for cell in points] == [1, 0, 1]
        assert "video_time" in {c.name for c in dataset.schema().index_columns()}
