import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import rerun.chunk as rrc
from jaxtyping import Float32, UInt8, UInt16

from depth_video_viewer.apis.lerobot_import import Config, load_metadata, main, validate_hevc_seekability
from depth_video_viewer.encode import join_ivf


def test_bad_shift_reports_metadata_path(tmp_path: Path) -> None:
    """A string shift must fail at ingest instead of breaking the logarithm during playback."""
    path = tmp_path / "info.json"
    path.write_text(
        '{"fps":30,"features":{"depth":{"info":{"is_depth_map":true,"video.depth_min":0.01,"video.depth_max":10,"video.shift":"3","video.use_log":true}}}}'
    )
    with pytest.raises(ValueError, match=r"info.json.*shift"):
        load_metadata(path, "depth")


@pytest.mark.parametrize(
    ("b_frames", "rgb_fps", "rgb_frames", "episodes"), [(0, 30, 8, 1), (3, 30, 8, 1), (0, 15, 8, 1), (0, 30, 7, 1), (0, 30, 8, 2)]
)
def test_b_frames_cannot_scramble_depth_or_rgb(
    tmp_path: Path, b_frames: int, rgb_fps: int, rgb_frames: int, episodes: int, capsys: pytest.CaptureFixture[str]
) -> None:
    """Catch reordered depth, hidden mapping error and RGB from a different clock or episode."""
    (tmp_path / "meta").mkdir()
    info: dict[str, float | bool] = {"is_depth_map": True, "video.depth_min": 1, "video.depth_max": 4, "video.shift": 3.5, "video.use_log": bool(b_frames)}
    (tmp_path / "meta/info.json").write_text(
        json.dumps({"fps": 30, "total_frames": 8, "total_episodes": episodes, "extra": True, "features": {"top_depth": {"info": info}}})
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
        "-r",
        "30",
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
    levels: UInt8[np.ndarray, "n"] = np.arange(rgb_frames, dtype=np.uint8) * 24 + 32
    color: UInt8[np.ndarray, "n h w"] = np.broadcast_to(levels[:, None, None], (rgb_frames, 64, 64))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "64x64", "-r", str(rgb_fps), "-i", "-", "-c:v", "libx264", str(rgb)],
        input=color.tobytes(),
        check=True,
    )
    out = tmp_path / "depth.rrd"
    if b_frames:
        with pytest.raises(ValueError, match="B-frames"):
            main(Config(tmp_path, out, feature="top_depth", reencode_no_bframes=False))
    main(Config(tmp_path, out, feature="top_depth", frames=6, reference=True, reencode_no_bframes=bool(b_frames)))
    report: str = capsys.readouterr().out
    assert "0 mismatched codes, max f32 vs f64-table diff " in report
    diff_mm: float = float(report.split("f64-table diff ")[1].split()[0])
    if b_frames:
        assert 0 < diff_mm < 0.003
    else:
        assert diff_mm == 0.000238
    batches = [chunk.to_record_batch() for chunk in rrc.RrdReader(out).store().stream()]
    fields = {name for batch in batches for name in batch.schema.names}
    assert {"DepthVideoStream:shift", "DepthImage:buffer", "Pinhole:image_from_camera"} <= fields
    aligned: bool = rgb_fps == 30 and rgb_frames == 8 and episodes == 1
    assert ("VideoStream:sample" in fields) == aligned
    if aligned:
        rgb_samples: list[bytes] = [
            bytes(row[0]) for batch in batches if "VideoStream:sample" in batch.schema.names for row in batch.column("VideoStream:sample").to_pylist()
        ]
        luma: bytes = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-f", "ivf", "-i", "-", "-vf", "extractplanes=y", "-f", "rawvideo", "-"], input=join_ivf(rgb_samples, 64, 64)
        )
        np.testing.assert_allclose(np.frombuffer(luma, np.uint8).reshape(-1, 64, 64).mean(axis=(1, 2)), levels[:6], atol=2)
    else:
        assert "Omitting RGB" in report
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


@pytest.mark.parametrize(
    "spec", ["{chunk_index:1000000000d}", "{chunk_index:11d}", "{chunk_index!r}", "{file_index.real}", "{chunk_index:{file_index}d}"]
)
def test_unbounded_video_template(tmp_path: Path, spec: str) -> None:
    """Unrestricted formatting can allocate gigabytes before path containment is checked."""
    path: Path = tmp_path / "info.json"
    path.write_text(
        '{"fps":30,"video_path":"{video_key}/' + spec + '.mp4","features":{"d":{"info":{"is_depth_map":true,'
        '"video.depth_min":0,"video.depth_max":4,"video.shift":1,"video.use_log":true}}}}'
    )
    with pytest.raises(ValueError, match="info.json.*video_path"):
        load_metadata(path, "d")


@pytest.mark.parametrize("fps", [1e-12, 1_000_001])
def test_invalid_frame_clock(tmp_path: Path, fps: float) -> None:
    """An extreme frame period can overflow nanoseconds before the second sample."""
    path: Path = tmp_path / "info.json"
    path.write_text(
        '{"fps":' + str(fps) + ',"features":{"d":{"info":{"is_depth_map":true,'
        '"video.depth_min":0,"video.depth_max":4,"video.shift":1,"video.use_log":true}}}}'
    )
    with pytest.raises(ValueError, match="info.json.*fps"):
        load_metadata(path, "d")
    null_fps: Path = tmp_path / "null_fps.json"
    null_fps.write_text(
        '{"fps":30,"features":{"d":{"info":{"is_depth_map":true,"video.fps":null,'
        '"video.depth_min":0,"video.depth_max":4,"video.shift":1,"video.use_log":true}}}}'
    )
    with pytest.raises(ValueError, match="null_fps.json.*fps"):
        load_metadata(null_fps, "d")


def test_copy_mode_seek_limit() -> None:
    """A final partial GOP of 1001 frames passes sequential decode but breaks the last seek."""
    key: bytes = b"\x00\x00\x00\x01\x26\x01"
    delta: bytes = b"\x00\x00\x01\x02\x01"
    full: list[bytes] = [key] + [delta] * 999
    validate_hevc_seekability(full)
    validate_hevc_seekability([*full, b"\x00\x00\x01\x2a\x01"])
    with pytest.raises(ValueError, match="1000.*re-encode"):
        validate_hevc_seekability([*full, delta])
    with pytest.raises(ValueError, match="frame 0.*re-encode"):
        validate_hevc_seekability([delta, key])
