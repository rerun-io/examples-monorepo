"""Unit tests for the Hilti × Trimble SLAM Challenge 2026 dataset converter (base, gt, sensor_metadata, cube)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import rerun.chunk as rrc
from conftest import assert_raw_root_guarded
from PIL import Image
from scipy.spatial.transform import Rotation
from test_hilti2026_source import write_synthetic_bag

if TYPE_CHECKING:
    from dataforge.datasets.hilti2026 import Hilti2026Dataset


def _jpeg_bytes(width: int, height: int, *, top_rgb: tuple[int, int, int], bottom_rgb: tuple[int, int, int]) -> bytes:
    """Create a real JPEG whose top half and bottom half have distinct colours so 180-deg rotation is observable."""
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[: height // 2] = top_rgb
    pixels[height // 2 :] = bottom_rgb
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _populate_raw_tree(root: Path, sequence: str = "floor_6_2025-06-18_run_1") -> Path:
    """Build a minimal offline Hilti 2026 raw tree with synthetic 64x64 dual-fisheye JPEGs, IMU, Kalibr YAML, GT, and masks."""
    width, height = 64, 64
    f_px: float = 20.0
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    calib_dir: Path = root / "camera_calibration"
    calib_dir.mkdir(parents=True, exist_ok=True)
    # cam0 raw: image-up (-y_cam) = -z_world when rig is upright; IMU +x points down (-z_world), matching Hilti's inverted mount.
    (calib_dir / "kalibr_imucam_chain.yaml").write_text(
        "%YAML:1.0 # OpenCV header\n"
        "cam0:\n"
        "  T_cam_imu:\n"
        "    - [0.0, 0.0, -1.0, 0.02]\n"
        "    - [1.0, 0.0, 0.0, 0.015]\n"
        "    - [0.0, -1.0, 0.0, -0.015]\n"
        "    - [0.0, 0.0, 0.0, 1.0]\n"
        "  camera_model: pinhole\n"
        "  distortion_model: equidistant\n"
        "  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]\n"
        f"  intrinsics: [{f_px}, {f_px}, {cx}, {cy}]\n"
        f"  resolution: [{width}, {height}]\n"
        "  timeshift_cam_imu: -0.0065711235601010635\n"
        "cam1:\n"
        "  T_cam_imu:\n"
        "    - [0.0, 0.0, 1.0, -0.02]\n"
        "    - [1.0, 0.0, 0.0, 0.015]\n"
        "    - [0.0, 1.0, 0.0, -0.024]\n"
        "    - [0.0, 0.0, 0.0, 1.0]\n"
        "  camera_model: pinhole\n"
        "  distortion_model: equidistant\n"
        "  distortion_coeffs: [0.0, 0.0, 0.0, 0.0]\n"
        f"  intrinsics: [{f_px}, {f_px}, {cx}, {cy}]\n"
        f"  resolution: [{width}, {height}]\n"
        "  timeshift_cam_imu: -0.0065666869131007294\n"
        "# cam0:\n"
        "#   camera_model: eucm\n"
        "#   intrinsics: [0.69, 0.89, 465.3, 465.32, 730.0, 720.0]\n"
        "# cam1:\n"
        "#   camera_model: eucm\n"
        "#   intrinsics: [0.689, 0.895, 465.4, 465.47, 733.0, 718.0]\n"
    )
    (calib_dir / "kalibr_imu_chain.yaml").write_text(
        "%YAML:1.0 # OpenCV header\n"
        "imu0:\n"
        "  accelerometer_noise_density: 0.00285891188\n"
        "  accelerometer_random_walk: 0.00130039805\n"
        "  gyroscope_noise_density: 0.00047032046\n"
        "  gyroscope_random_walk: 0.00036433633\n"
        "  update_rate: 1000\n"
    )
    (calib_dir / "rs_config.yaml").write_text('readout_order: "top_to_bottom"\nframe_readout_time: 31.05122184753418\n')
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[0, 0] = 255
    for cam in (0, 1):
        Image.fromarray(mask).save(calib_dir / f"mask_cam{cam}.png")

    (root / "SEQUENCES.md").write_text(
        "| Sequence | Dynamic init. | Low-light | Clutter | Aggressive motion | Poor texture |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| floor\\_6\\_2025-06-18\\_run\\_1 | ✓ | ✗ | ✗ | ✗ | ✗ |\n"
        "| floor\\_2\\_2025-10-28\\_run\\_2 | ✗ | ✓ | ✓ | ✓ | ✗ |\n"
    )

    # Path: data/floor_6/2025-06-18/run_1/rosbag/rosbag.db3
    parts = sequence.split("_")
    floor = f"{parts[0]}_{parts[1]}"
    date = parts[2]
    run = f"{parts[3]}_{parts[4]}"
    bag_path: Path = root / "data" / floor / date / run / "rosbag" / "rosbag.db3"
    bag_path.parent.mkdir(parents=True, exist_ok=True)

    # 12 frames at 30 Hz starting at 10000.0 s.
    base_ns: int = 10_000_000_000_000
    step_ns: int = 33_333_333
    frame_times = [base_ns + i * step_ns for i in range(12)]
    jpg0 = _jpeg_bytes(width, height, top_rgb=(20, 40, 220), bottom_rgb=(220, 40, 20))
    jpg1 = _jpeg_bytes(width, height, top_rgb=(20, 220, 40), bottom_rgb=(220, 220, 20))
    # IMU: with world_R_cam0 = Rx(-90) @ ... wait: cam0_R_imu has row1=[1,0,0] (cam0_y = +imu_x).
    # Choose world_R_rig = R(imu -> world) such that imu -x = +z_world (so gravity reaction along +z_world is accel=(-9.81, 0, 0) in IMU).
    world_R_rig = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    cam0_R_imu = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    world_R_cam0 = world_R_rig @ cam0_R_imu.T
    q_world_cam0 = Rotation.from_matrix(world_R_cam0).as_quat()
    imu_samples = [
        (base_ns - 10_000_000 + k * 5_000_000, (0.01, -0.02, 0.03), (-9.80665, 0.0, 0.0))
        for k in range(100)
    ]
    write_synthetic_bag(
        bag_path,
        cam0=[(t, jpg0) for t in frame_times],
        cam1=[(t, jpg1) for t in frame_times],
        imu=imu_samples,
    )

    gt_dir: Path = root / "groundtruth"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_lines = ["# timestamp tx ty tz qx qy qz qw"]
    for i, t in enumerate(frame_times[2:]):
        gt_lines.append(
            f"{t // 1_000_000_000}.{t % 1_000_000_000:09d} {0.1 * i:.6f} 0.0 1.2 "
            f"{q_world_cam0[0]:.9f} {q_world_cam0[1]:.9f} {q_world_cam0[2]:.9f} {q_world_cam0[3]:.9f}"
        )
    (gt_dir / f"{sequence}.txt").write_text("\n".join(gt_lines) + "\n")
    return bag_path


def test_hilti2026_is_registered_with_30_remote_sequences_and_two_smoke_segments() -> None:
    from dataforge.datasets.hilti2026 import Hilti2026Config
    from dataforge.datasets.registry import dataset_defaults

    cfg = dataset_defaults["hilti2026"]
    assert isinstance(cfg, Hilti2026Config)
    assert cfg.command == "hilti2026"
    assert cfg.name == "hilti2026"
    assert cfg.smoke_segments == ("floor_6_2025-06-18_run_1", "floor_2_2025-10-28_run_2")

    ds = cfg.setup()
    rows = ds.remote_sequences()
    assert len(rows) == 30
    assert {r.key for r in rows} >= set(cfg.smoke_segments)
    assert all(r.size_bytes is not None and r.size_bytes > 2_000_000_000 for r in rows)
    assert all(r.group.startswith("floor_") for r in rows)


def test_hilti2026_raw_root_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge.datasets.hilti2026 import Hilti2026Config

    raw = tmp_path / "raw"
    _populate_raw_tree(raw)
    ds = Hilti2026Config(root=raw).setup()
    pairs = ds.discover()
    assert len(pairs) == 1
    identity, source = pairs[0]
    assert ds.raw_files(identity, source) == (source.bag_path,)
    assert_raw_root_guarded("hilti2026", source, tmp_path, monkeypatch)


def test_the_card_shows_the_trail_and_the_lens_frusta_and_no_cube_face_or_mask() -> None:
    """``dataforge-preview`` copies what the card selects, so a cube face or a mask on the card is also in every preview layer."""
    from dataforge import preview
    from dataforge.datasets.hilti2026 import Hilti2026Config

    # Every entity the base, gt, sensor_metadata and cube layers write.
    entities: list[str] = ["/", "/world/rig_00", "/world/rig_00/imu_00", "/world/rig_00/imu_00/accel", "/world/rig_00/imu_00/gyro"]
    entities += ["/world/runs/gt/trail", "/world/runs/gt/trajectory"]
    for cam in range(8):
        node: str = f"/world/rig_00/cam_{cam:02d}"
        entities += [node, f"{node}/pinhole", f"{node}/pinhole/video", f"{node}/pinhole/static_mask"]

    card = Hilti2026Config().setup().table_blueprint()
    camera: preview.PreviewCamera | None = preview.pane_camera(card)
    assert camera == preview.PreviewCamera(0, 0)
    assert preview.card_entities(preview.entity_placeholders(entities), card, camera) == {
        "/", "/world", "/world/rig_00", "/world/rig_00/cam_00", "/world/rig_00/cam_00/pinhole", "/world/rig_00/cam_01", "/world/rig_00/cam_01/pinhole",
        "/world/rig_00/imu_00", "/world/rig_00/imu_00/accel", "/world/rig_00/imu_00/gyro", "/world/runs/gt/trail",
    }  # fmt: skip


def _read_static_columns(rrd_path: Path) -> dict[str, list[object]]:
    """Collect static chunk component values keyed by ``'<entity>:<component>'``."""
    out: dict[str, list[object]] = {}
    for chunk in rrc.RrdReader(rrd_path).stream():
        if not chunk.is_static:
            continue
        batch = chunk.to_record_batch()
        for name in batch.schema.names:
            out[f"{chunk.entity_path}:{name}"] = batch.column(name).to_pylist()
    return out


def _video_sample_times(rrd_path: Path, entity: str) -> np.ndarray:
    """Sorted ``video_time`` stamps (int64 ns) for every non-null ``VideoStream:sample`` row at ``entity``."""
    import pyarrow as pa
    import pyarrow.compute as pc

    parts: list[np.ndarray] = []
    for chunk in rrc.RrdReader(rrd_path).stream():
        if chunk.is_static or str(chunk.entity_path) != entity:
            continue
        batch = chunk.to_record_batch()
        if "VideoStream:sample" not in batch.schema.names:
            continue
        valid = pc.is_valid(batch.column("VideoStream:sample"))
        times = pc.filter(batch.column("video_time").cast(pa.int64()), valid).to_numpy(zero_copy_only=False)
        if times.size:
            parts.append(times)
    return np.sort(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)


def _software_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Hilti2026Dataset:
    """The converter on a synthetic raw tree under ``tmp_path``, encoding with software libsvtav1 so unit tests stay GPU-free."""
    import torch

    from dataforge import dual_fisheye_layers
    from dataforge.datasets import hilti2026
    from dataforge.datasets.hilti2026 import Hilti2026Config

    raw = tmp_path / "raw"
    _populate_raw_tree(raw)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))

    def fake_encode(frames, output: Path, *, source, fps: int, gop: int = 30, cq: int = 32, rotate_cw_quarter_turns: int = 0, **_: object) -> int:
        imgs = []
        for raw_jpg in frames:
            arr = np.asarray(Image.open(io.BytesIO(bytes(raw_jpg))).convert("RGB"), dtype=np.uint8)
            if rotate_cw_quarter_turns:
                arr = np.ascontiguousarray(np.rot90(arr, k=-rotate_cw_quarter_turns))
            imgs.append(arr)
        tensor = torch.from_numpy(np.stack(imgs)).permute(0, 3, 1, 2).unsqueeze(0)
        return dual_fisheye_layers.encode_videos([tensor], [output], width=imgs[0].shape[1], height=imgs[0].shape[0], gop=gop, cq=cq, device=torch.device("cpu"), codec="libsvtav1")

    monkeypatch.setattr(hilti2026, "require_av1_nvenc", lambda *_: None)
    monkeypatch.setattr(hilti2026, "resolve_ffmpeg", lambda: Path("ffmpeg"))
    monkeypatch.setattr(hilti2026, "encode_frames_to_mp4", fake_encode)
    monkeypatch.setattr(dual_fisheye_layers, "av1_nvenc_encodes", lambda: False)

    return Hilti2026Config(root=raw, cube_face_size=32, cube_device="cpu").setup()


def test_hilti2026_converts_all_four_layers_without_sidecars(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic end-to-end conversion writes base, gt, sensor_metadata, and full-rate cube RRDs on CPU with zero sidecars."""
    from dataforge import paths

    ds = _software_dataset(tmp_path, monkeypatch)
    out = tmp_path / "out"
    pairs = ds.discover()
    assert len(pairs) == 1
    identity, source = pairs[0]
    base_path = ds.convert(identity, source, force=False)

    targets = ds.targets(identity)
    assert base_path == targets[paths.BASE_LAYER]
    for layer in ("base", "gt", "sensor_metadata", "cube"):
        assert targets[layer].is_file(), f"missing {layer}"
    assert not (out / paths.SIDECAR_DIR).exists(), "no sidecars may be written"

    # Check base layer contents.
    base_statics = _read_static_columns(targets["base"])
    assert "/world/rig_00/cam_00/pinhole/video:VideoStream:codec" in base_statics
    assert "/world/rig_00/cam_01/pinhole/video:VideoStream:codec" in base_statics
    video_archetypes = {col.split(":")[1] for col in base_statics if "/pinhole/video:" in col} - {"rerun.controls.RowId"}
    assert video_archetypes == {"VideoStream"}, "each lens video is one VideoStream and nothing else"
    assert "/world/rig_00/cam_00/pinhole/static_mask:SegmentationImage:buffer" in base_statics
    assert "/world/rig_00/cam_01/pinhole/static_mask:SegmentationImage:buffer" in base_statics
    assert base_statics["/world/rig_00/cam_00:rolling_shutter_readout_s"][0][0] == pytest.approx(-0.03105122184753418)
    assert base_statics["/world/rig_00/cam_00:image_rotation_cw_deg"][0][0] == 180
    assert base_statics["/__properties/capture:license"][0][0] == "CC BY-NC-SA 3.0"
    assert base_statics["/__properties/capture:dynamic_init"][0][0] is True

    # Check sensor_metadata layer contents.
    meta_statics = _read_static_columns(targets["sensor_metadata"])
    assert meta_statics["/world/rig_00/imu_00:simplecv.ImuTimeShift:applied_ns"][0][0] == 6_568_905
    assert meta_statics["/world/rig_00/imu_00:simplecv.ImuTimeShift:spread_ns"][0][0] == 4_437
    assert meta_statics["/world/rig_00/cam_00:simplecv.CameraImuTimeOffset:offset_ns"][0][0] == -6_571_124
    assert meta_statics["/world/rig_00/cam_01:simplecv.CameraImuTimeOffset:offset_ns"][0][0] == -6_566_687

    # Check gt layer contents.
    gt_statics = _read_static_columns(targets["gt"])
    assert gt_statics["/__properties/gt:world_up"][0][0] == "+z"
    assert gt_statics["/__properties/gt:measured_world_up_axis"][0][0] == "+z"
    assert gt_statics["/__properties/gt:num_poses"][0][0] == 10

    # Check cube layer contents: full base camera rate (1:1 frames & timestamps).
    cube_statics = _read_static_columns(targets["cube"])
    base_times = _video_sample_times(targets["base"], "/world/rig_00/cam_00/pinhole/video")
    assert base_times.size == 12
    for cam in range(2, 8):
        entity = f"/world/rig_00/cam_{cam:02d}/pinhole/video"
        assert f"{entity}:VideoStream:codec" in cube_statics
        assert f"/world/rig_00/cam_{cam:02d}/pinhole/static_mask:SegmentationImage:buffer" in cube_statics
        face_times = _video_sample_times(targets["cube"], entity)
        np.testing.assert_array_equal(face_times, base_times)
    assert cube_statics["/__properties/cube:face_size"][0][0] == 32
    assert cube_statics["/__properties/cube:stride"][0][0] == 1
    assert cube_statics["/__properties/cube:framesets"][0][0] == 12


@pytest.mark.parametrize(
    ("layer", "unused"),
    [
        ("base", ("camera_calibration/kalibr_imu_chain.yaml", "groundtruth/*.txt")),
        ("gt", ("camera_calibration/kalibr_imu_chain.yaml", "camera_calibration/rs_config.yaml", "camera_calibration/mask_cam*.png", "SEQUENCES.md", "data/**/rosbag.db3")),
        ("sensor_metadata", ("camera_calibration/rs_config.yaml", "camera_calibration/mask_cam*.png", "SEQUENCES.md", "groundtruth/*.txt", "data/**/rosbag.db3")),
        ("cube", ("camera_calibration/kalibr_imu_chain.yaml", "camera_calibration/rs_config.yaml", "SEQUENCES.md", "groundtruth/*.txt", "data/**/rosbag.db3")),
    ],
)
def test_one_layer_is_rebuilt_without_the_raw_files_it_does_not_read(layer: str, unused: tuple[str, ...], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = _software_dataset(tmp_path, monkeypatch)
    ((identity, source),) = ds.discover()
    ds.convert(identity, source, force=False)
    rebuilt: Path = ds.targets(identity)[layer]
    rebuilt.unlink()
    for pattern in unused:
        files: list[Path] = list((tmp_path / "raw").glob(pattern))
        assert files, pattern
        for file in files:
            file.unlink()

    ds.convert(identity, source, force=False)
    assert rebuilt.is_file()
