"""Tests for logging ViewNeXt camera trajectories, images, and videos to Rerun."""

import io
import json
from pathlib import Path

import av
import numpy as np
import pytest
import rerun as rr
from PIL import Image
from rerun.chunk import RrdReader

from viewnext_rerun.lift_blob import Lift
from viewnext_rerun.project import image_media_type, project_from_photos
from viewnext_rerun.rerun_log import default_blueprint, log_points, log_run, logged_placements, logged_points, logged_views, make_pinhole


def _write_cameras(out_dir: Path, count: int, *, path_wh: tuple[int, int] = (64, 64), path_k: list[list[float]] | None = None) -> None:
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
        "targets": {"path": {"kind": "views", "width": path_wh[0], "height": path_wh[1], "c2w": c2ws, "K": [path_k or k] * count}},
        "keyframes": [],
    }
    (out_dir / "cameras.json").write_text(json.dumps(payload))
    Image.new("RGB", (64, 64), (120, 80, 40)).save(out_dir / "input-00.jpg")


def _write_mp4(path: Path, n_frames: int, wh: tuple[int, int] = (64, 64)) -> None:
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width, stream.height = wh
        stream.pix_fmt = "yuv420p"
        for i in range(n_frames):
            arr = np.full((wh[1], wh[0], 3), i * 20 % 255, dtype=np.uint8)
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
    rec.disconnect()
    assert logged == 3
    assert logged_views(rrd_path) == [(tmp_path / f"view-{i:02d}.jpg").read_bytes() for i in range(3)]


def test_the_points_of_a_projects_visible_photos_come_back_scaled(tmp_path: Path) -> None:
    lifts = [Lift({"c2w": (np.eye(4) * scale / 3).tolist(), "scale": scale, "width": 4, "height": 3, "K": np.eye(3).tolist()}, np.arange(2, dtype=np.uint32), np.arange(6, dtype=np.float32).reshape(2, 3), np.zeros((2, 3), np.uint8)) for scale in (1.1, 5.0, 2.0)]
    project = project_from_photos(["a", "hidden", "c"], [b"\xff\xd8\xff"] * 3, lifts)
    project["views"][1]["visible"] = False
    rec = rr.RecordingStream("viewnext-test-points", recording_id="points-1")
    rec.save(str(tmp_path / "points.rrd"))
    log_points(project, recording=rec)
    rec.disconnect()
    first, last = logged_points(tmp_path / "points.rrd")
    np.testing.assert_array_equal(first, lifts[0].points * 1.1)
    np.testing.assert_array_equal(last, lifts[2].points * 2)
    for (c2w, scale), lift in zip(logged_placements(tmp_path / "points.rrd"), (lifts[0], lifts[2]), strict=True):
        np.testing.assert_array_equal(c2w, np.asarray(lift.header["c2w"]))
        assert scale == lift.header["scale"]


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


def test_a_png_input_under_a_jpg_name_is_logged_as_png(tmp_path: Path) -> None:
    _write_cameras(tmp_path, 1)
    Image.new("RGB", (64, 64), (1, 2, 3)).save(tmp_path / "input-00.jpg", format="PNG")
    assert image_media_type((tmp_path / "input-00.jpg").read_bytes()) == rr.MediaType.PNG
    assert image_media_type(b"\xff\xd8\xff\xe0") == rr.MediaType.JPEG
    with pytest.raises(ValueError, match="neither PNG nor JPEG"):
        image_media_type(b"GIF89a")
    rec = rr.RecordingStream("viewnext-test-png", recording_id="png-1")
    rec.save(str(tmp_path / "png.rrd"))
    log_run(tmp_path, mode="image", recording=rec)


def _target_pinholes(rrd: Path) -> dict[str, list[tuple[tuple[int, int], np.ndarray]]]:
    """Every (resolution, K) row logged under a `/world/target*` entity of `rrd`, keyed by entity."""
    rows: dict[str, list[tuple[tuple[int, int], np.ndarray]]] = {}
    for chunk in RrdReader(rrd).stream():
        if not chunk.entity_path.startswith("/world/target"):
            continue
        batch = chunk.to_record_batch()
        if "Pinhole:resolution" not in batch.schema.names:
            continue
        for res, k in zip(batch.column("Pinhole:resolution").to_pylist(), batch.column("Pinhole:image_from_camera").to_pylist(), strict=True):
            # Pinhole stores K column-major.
            rows.setdefault(chunk.entity_path, []).append(((round(res[0][0]), round(res[0][1])), np.asarray(k[0], dtype=np.float64).reshape(3, 3).T))
    return rows


def _target_image_sizes(rrd: Path) -> dict[str, set[tuple[int, int]]]:
    """The decoded size of every encoded image logged under a `/world/target*` entity of `rrd`."""
    sizes: dict[str, set[tuple[int, int]]] = {}
    for chunk in RrdReader(rrd).stream():
        batch = chunk.to_record_batch()
        if not chunk.entity_path.startswith("/world/target") or "EncodedImage:blob" not in batch.schema.names:
            continue
        for blob in batch.column("EncodedImage:blob").to_pylist():
            sizes.setdefault(chunk.entity_path, set()).add(Image.open(io.BytesIO(bytes(blob[0]))).size)
    return sizes


@pytest.mark.parametrize(
    ("path_wh", "path_k", "view_wh", "expected_k"),
    [
        # 4:3 at 480p: a plain 0.625 scale of the 1024x768 studio path.
        ((1024, 768), [[942.5, 0.0, 512.0], [0.0, 942.5, 384.0], [0.0, 0.0, 1.0]], (640, 480), [[589.0625, 0.0, 320.0], [0.0, 589.0625, 240.0], [0.0, 0.0, 1.0]]),
        # 16:9 at 480p: the 1280x720 path covers 853x480, then loses 10 px on the left (cover_K).
        ((1280, 720), [[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]], (832, 480), [[666.40625, 0.0, 416.5], [0.0, 2000.0 / 3.0, 240.0], [0.0, 0.0, 1.0]]),
    ],
)
def test_target_pinholes_take_the_rendered_view_size(
    tmp_path: Path, path_wh: tuple[int, int], path_k: list[list[float]], view_wh: tuple[int, int], expected_k: list[list[float]]
) -> None:
    _write_cameras(tmp_path, 2, path_wh=path_wh, path_k=path_k)
    for i in range(2):
        Image.new("RGB", view_wh, (i * 50, 100, 150)).save(tmp_path / f"view-{i:02d}.jpg")
    rec = rr.RecordingStream("viewnext-test-size", recording_id="size-1")
    rrd_path = tmp_path / "size.rrd"
    rec.save(str(rrd_path))
    log_run(tmp_path, mode="image", recording=rec)
    rec.disconnect()

    pinholes = _target_pinholes(rrd_path)
    images = _target_image_sizes(rrd_path)
    assert set(pinholes) == {"/world/targets/view_00/pinhole", "/world/targets/view_01/pinhole", "/world/target/pinhole"}
    for entity, rows in pinholes.items():
        assert images[entity] == {view_wh}, entity
        for resolution, k in rows:
            assert resolution == view_wh, entity
            np.testing.assert_allclose(k, expected_k, rtol=1e-6)


def test_video_target_pinhole_takes_the_video_frame_size(tmp_path: Path) -> None:
    _write_cameras(tmp_path, 3, path_wh=(128, 96), path_k=[[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]])
    _write_mp4(tmp_path / "video.mp4", 3, wh=(64, 48))
    rec = rr.RecordingStream("viewnext-test-vid-size", recording_id="vid-size-1")
    rrd_path = tmp_path / "vid_size.rrd"
    rec.save(str(rrd_path))
    log_run(tmp_path, mode="video", recording=rec)
    rec.disconnect()

    rows = _target_pinholes(rrd_path)["/world/target/pinhole"]
    assert len(rows) == 3
    for resolution, k in rows:
        assert resolution == (64, 48)
        np.testing.assert_allclose(k, [[50.0, 0.0, 32.0], [0.0, 50.0, 24.0], [0.0, 0.0, 1.0]])
