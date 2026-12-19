"""Tests for logging ViewNeXt camera trajectories, images, and videos to Rerun."""

import json
from pathlib import Path

import av
import numpy as np
import rerun as rr
from PIL import Image

from viewnext_rerun.rerun_log import default_blueprint, log_run, make_pinhole


def _write_cameras(out_dir: Path, count: int) -> None:
    eye: list[list[float]] = np.eye(4, dtype=float).tolist()
    k: list[list[float]] = [[320.0, 0.0, 32.0], [0.0, 320.0, 32.0], [0.0, 0.0, 1.0]]
    c2ws: list[list[list[float]]] = []
    for i in range(count):
        mat = np.eye(4, dtype=float)
        mat[0, 3] = 0.1 * i
        c2ws.append(mat.tolist())
    payload = {
        "convention": "OpenCV c2w",
        "fps": 24,
        "inputs": [{"image": "inputs/00.png", "name": "input0", "c2w": eye, "K": k, "width": 64, "height": 64}],
        "targets": {"path": {"kind": "views", "width": 64, "height": 64, "c2w": c2ws, "K": [k] * count}},
        "keyframes": [],
    }
    (out_dir / "cameras.json").write_text(json.dumps(payload))
    Image.new("RGB", (64, 64), (120, 80, 40)).save(out_dir / "input-00.jpg")


def _write_mp4(path: Path, n_frames: int) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = 64
        stream.height = 64
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            arr = np.full((64, 64, 3), i * 20 % 255, dtype=np.uint8)
            for pkt in stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def test_make_pinhole_and_blueprint() -> None:
    k = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pinhole: rr.Pinhole = make_pinhole(k, 640, 480)
    assert isinstance(pinhole, rr.Pinhole)
    assert default_blueprint("image") is not None
    assert default_blueprint("video") is not None


def test_log_run_image_mode_writes_rrd(tmp_path: Path) -> None:
    _write_cameras(tmp_path, 3)
    for i in range(3):
        Image.new("RGB", (64, 64), (i * 50, 100, 150)).save(tmp_path / f"view-{i:02d}.jpg")
    rec = rr.RecordingStream("viewnext-test-img", recording_id="img-1")
    rrd_path = tmp_path / "out_img.rrd"
    rec.save(str(rrd_path))
    logged: int = log_run(tmp_path, mode="image", prompt="courtyard view", recording=rec)
    rec.flush()
    assert logged == 3
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0


def test_log_run_video_mode_writes_rrd(tmp_path: Path) -> None:
    _write_cameras(tmp_path, 4)
    _write_mp4(tmp_path / "video.mp4", 4)
    rec = rr.RecordingStream("viewnext-test-vid", recording_id="vid-1")
    rrd_path = tmp_path / "out_vid.rrd"
    rec.save(str(rrd_path))
    logged: int = log_run(tmp_path, mode="video", prompt="flythrough", recording=rec)
    rec.flush()
    assert logged == 4
    assert rrd_path.is_file() and rrd_path.stat().st_size > 0
