"""The example run end to end (GPU, weights): upstream's outputs."""

from pathlib import Path

import av
import pytest

from fdanyone_rerun.outputs import read_camera_rig, read_run_metadata

pytestmark = pytest.mark.integration


def test_example_run_is_the_space_policy(example_run: Path) -> None:
    metadata = read_run_metadata(example_run)
    rig = read_camera_rig(example_run)
    assert metadata.input.num_frames == 121
    assert metadata.generation.inference_steps == 4
    assert [camera.pitch for camera in rig.cameras] == [15] * 6
    assert [round(camera.yaw) for camera in rig.cameras] == [0, 60, 120, 180, 240, 300]
    for camera in rig.cameras:
        with av.open(str(example_run / camera.video)) as container:
            stream = container.streams.video[0]
            frames: int = sum(1 for _ in container.decode(stream))
            assert (stream.codec_context.width, stream.codec_context.height) == (camera.image_width, camera.image_height)
        assert frames == 121

