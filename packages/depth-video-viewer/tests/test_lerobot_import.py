import subprocess
from pathlib import Path

import numpy as np
import pytest
import rerun.chunk as rrc
from jaxtyping import Float32, UInt16

from depth_video_viewer.apis.lerobot_import import Config, load_metadata, main


def test_bad_shift_reports_metadata_path(tmp_path: Path) -> None:
    """A string shift must fail at ingest instead of breaking the logarithm during playback."""
    path = tmp_path / "info.json"
    path.write_text(
        '{"fps":30,"features":{"depth":{"info":{"is_depth_map":true,"video.depth_min":0.01,"video.depth_max":10,"video.shift":"3","video.use_log":true}}}}'
    )
    with pytest.raises(ValueError, match=r"info.json.*shift"):
        load_metadata(path, "depth")


@pytest.mark.parametrize("b_frames", [0, 3])
def test_b_frames_cannot_scramble_depth_or_rgb(tmp_path: Path, b_frames: int) -> None:
    """Passing MP4 packets in decode order swaps frames, and omitting Annex B headers breaks seeks."""
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(
        '{"fps":30,"extra":true,"features":{"top_depth":{"info":{"is_depth_map":true,'
        '"video.depth_min":1,"video.depth_max":4,"video.shift":0,"video.use_log":false}}}}'
    )
    videos = tmp_path / "videos"
    path = videos / "top_depth/chunk-000/file-000.mp4"
    path.parent.mkdir(parents=True)
    codes: UInt16[np.ndarray, "n h w"] = np.arange(8 * 64 * 64, dtype=np.uint16).reshape(8, 64, 64) % 4096
    codes[:, 0, 0] = np.arange(8)
    cmd: list[str] = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray12le",
        "-s",
        "64x64",
        "-i",
        "-",
        "-c:v",
        "libx265",
        "-x265-params",
        f"lossless=1:bframes={b_frames}:b-adapt=0:pools=1:log-level=error",
        str(path),
    ]
    subprocess.run(cmd, input=codes.tobytes(), check=True)
    rgb = videos / "top/chunk-000/file-000.mp4"
    rgb.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x64", "-frames:v", "8", "-c:v", "libx264", str(rgb)], check=True)
    out = tmp_path / "depth.rrd"
    if b_frames:
        with pytest.raises(ValueError, match="B-frames"):
            main(Config(tmp_path, out, feature="top_depth", reencode_no_bframes=False))
    main(Config(tmp_path, out, feature="top_depth", frames=6, reference=True, reencode_no_bframes=bool(b_frames)))
    batches = [chunk.to_record_batch() for chunk in rrc.RrdReader(out).store().stream()]
    fields = {name for batch in batches for name in batch.schema.names}
    assert {"DepthVideoStream:shift", "DepthImage:buffer", "VideoStream:sample", "Pinhole:image_from_camera"} <= fields
    samples = [
        bytes(row[0])
        for batch in batches
        if "DepthVideoStream:sample" in batch.schema.names
        for row in batch.column("DepthVideoStream:sample").to_pylist()
    ]
    assert len(samples) == 6
    reference: bytes = b"".join(
        bytes(row[0]) for batch in batches if "DepthImage:buffer" in batch.schema.names for row in batch.column("DepthImage:buffer").to_pylist()
    )
    metres: Float32[np.ndarray, "n h w"] = np.frombuffer(reference, "<f4").reshape(6, 64, 64)
    np.testing.assert_array_equal(metres[0, 0, 0], 1.0)
    np.testing.assert_array_equal(metres[:, -1, -1], 4.0)
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "hevc", "-i", "-", "-f", "rawvideo", "-"], input=b"".join(samples), capture_output=True, check=True
    ).stdout
    assert raw == codes[:6].tobytes()


def test_bad_template_names_metadata_path(tmp_path: Path) -> None:
    """A misspelled chunk placeholder must not leak a KeyError after metadata loading."""
    path = tmp_path / "info.json"
    path.write_text(
        '{"fps":30,"video_path":"{video_key}/{chunk}.mp4","features":{"d":{"info":{"is_depth_map":true,'
        '"video.depth_min":0,"video.depth_max":4,"video.shift":1,"video.use_log":true}}}}'
    )
    with pytest.raises(ValueError, match="info.json.*chunk"):
        load_metadata(path, "d")
