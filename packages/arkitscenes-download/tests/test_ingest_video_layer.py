"""The video layer: Rerun's Mp4Reader reads the encoded track, and its samples move onto the shared capture clock."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from rerun.chunk import RrdReader

pytest.importorskip("depth_png", reason="the ingest CLI needs depth_png from the ingest environment")

from arkitscenes_download.ingest.cli import _write_video_layer  # noqa: E402
from arkitscenes_download.ingest.mov import VideoSamples  # noqa: E402
from arkitscenes_download.ingest.paths import TIMELINE, VIDEO_WIDE  # noqa: E402

NUM_FRAMES: int = 25


@pytest.fixture
def av1_mp4(tmp_path: Path) -> Path:
    """A 25-frame AV1 test pattern with a keyframe every 10 frames."""
    ffmpeg: str | None = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is unavailable")
    path: Path = tmp_path / "track.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=10", "-frames:v", str(NUM_FRAMES), "-c:v", "libsvtav1", "-g", "10", str(path)],
        check=True,
        capture_output=True,
    )
    return path


def test_video_layer_puts_every_sample_on_the_capture_clock(av1_mp4: Path, tmp_path: Path) -> None:
    """Samples land on the given capture times (not the file's PTS), keyframe markers stay on keyframe samples."""
    epoch: float = 100.0
    frame_times_s: np.ndarray = epoch + np.cumsum(np.r_[0.0, np.full(NUM_FRAMES - 1, 1.0 / 60.0) + np.linspace(0.0, 0.003, NUM_FRAMES - 1)])
    video = VideoSamples(av1_mp4, False, "svt_av1", "-c:v libsvtav1", "ffmpeg test", 0.0, np.zeros(NUM_FRAMES))
    output: Path = tmp_path / "video_wide.rrd"

    _write_video_layer(output, "segment", VIDEO_WIDE, video, frame_times_s, epoch)

    sample_ns: list[int] = []
    keyframe_ns: list[int] = []
    static_columns: set[str] = set()
    for chunk in RrdReader(output).stream():
        assert str(chunk.entity_path) == f"/{VIDEO_WIDE}"
        batch = chunk.to_record_batch()
        if chunk.is_static:
            static_columns |= set(batch.schema.names)
            continue
        times: list[int] = batch.column(TIMELINE).cast("int64").to_pylist()
        if "VideoStream:sample" in batch.schema.names:
            sample_ns += times
        else:
            keyframe_ns += times
    expected_ns: list[int] = rr.TimeColumn(TIMELINE, duration=frame_times_s - epoch).as_arrow_array().cast("int64").to_pylist()
    assert sample_ns == expected_ns
    assert keyframe_ns == [expected_ns[0], expected_ns[10], expected_ns[20]]
    assert {"VideoStream:codec", "encoder", "encoder_settings", "ffmpeg_version"} <= static_columns


def test_video_layer_rejects_a_frame_count_mismatch(av1_mp4: Path, tmp_path: Path) -> None:
    """A track whose sample count differs from its capture times fails instead of misplacing frames."""
    video = VideoSamples(av1_mp4, False, "svt_av1", "-c:v libsvtav1", "ffmpeg test", 0.0, np.zeros(NUM_FRAMES))
    with pytest.raises(ValueError, match="samples"):
        _write_video_layer(tmp_path / "video_wide.rrd", "segment", VIDEO_WIDE, video, 100.0 + np.arange(NUM_FRAMES - 1) / 60.0, 100.0)
    assert not (tmp_path / "video_wide.rrd").exists()
