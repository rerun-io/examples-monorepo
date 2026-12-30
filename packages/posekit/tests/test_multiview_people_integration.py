"""The whole path on a real multi-camera recording: catalog segment -> masks -> layer file -> id images."""

import os
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from simplecv.catalog_layers import serve_local_segment
from simplecv.segmentation_media import decode_segmentation_png

from posekit.multiview_people import layer
from posekit.multiview_people.clip import ClipSource, PeopleClip, default_cameras, segment_cameras, segment_clip
from posekit.multiview_people.rig_tracker import RigPeopleTracker, RigTrackerConfig

pytestmark = pytest.mark.integration

RECORDING: str | None = os.environ.get("POSEKIT_MULTIVIEW_PEOPLE_RRD")
"""A base recording with two or more fixed, calibrated and synchronized cameras that see at least one person together."""
FRAMES: int = 45


@pytest.mark.skipif(RECORDING is None or not Path(RECORDING).is_file(), reason="POSEKIT_MULTIVIEW_PEOPLE_RRD does not name a recording")
def test_a_recording_becomes_a_layer_with_one_id_per_person(tmp_path: Path) -> None:
    assert RECORDING is not None
    with serve_local_segment(Path(RECORDING), {}, dataset="base") as local:
        cameras = default_cameras(segment_cameras(local.dataset, local.segment))[:4]
        source: ClipSource = ClipSource.open(local.dataset, local.segment, cameras, "video_time")
        clip: PeopleClip = segment_clip(source, RigPeopleTracker(len(cameras), RigTrackerConfig()), frames=range(FRAMES))
        saved: Path = clip.write(tmp_path / "people.rrd")
    shared: list[int] = [i for i, record in clip.people.items() if len(record.cameras) >= 2]
    assert shared
    with rr.server.Server(datasets={"d": [str(saved)]}) as server:
        client = server.client()  # the reader needs it alive
        table = client.get_dataset("d").reader(index="video_time").to_arrow_table()
    seen: list[int] = []
    for camera in cameras:
        cells = [c for c in table.column(f"{layer.segmentation_entity(camera.name)}:EncodedSegmentationImage:blob").to_pylist() if c]
        assert len(cells) == FRAMES
        seen.append(sum(shared[0] + 1 in np.unique(decode_segmentation_png(bytes(cell[0]))) for cell in cells))
    assert sum(count > FRAMES // 2 for count in seen) >= 2  # the same id in two cameras for most of the clip
