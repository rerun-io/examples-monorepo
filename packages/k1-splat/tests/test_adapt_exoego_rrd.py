import numpy as np
import pytest
from jaxtyping import Float64, Int64
from serde import SerdeError
from serde.json import from_json, to_json

from k1_splat.apis.adapt_exoego_rrd import KeyframeSplit, select_keyframes
from k1_splat.config import CameraCalibConfig
from k1_splat.manifest import ExoegoPrepMeta, Frame, Manifest


def test_select_keyframes_thins_stationary_and_isolates_holdouts() -> None:
    n_frames: int = 180
    # 30 fps stream: first 90 frames (3.0 s) stationary, next 90 frames move 0.03 m/frame along +X.
    timestamps_ns: Int64[np.ndarray, "180"] = np.arange(n_frames, dtype=np.int64) * 33_333_333
    cam0_poses: dict[int, Float64[np.ndarray, "4 4"]] = {}
    for i in range(n_frames):
        pose: Float64[np.ndarray, "4 4"] = np.eye(4, dtype=np.float64)
        pose[0, 3] = 0.0 if i < 90 else (i - 90) * 0.03
        cam0_poses[i] = pose

    eligible: list[int] = list(range(n_frames))
    split: KeyframeSplit = select_keyframes(
        eligible,
        timestamps_ns,
        cam0_poses,
        train_stride=6,
        min_motion_m=0.04,
        min_rot_deg=3.0,
        max_idle_s=1.5,
        holdout_count=10,
    )
    assert len(split.holdout_indices) == 10
    assert set(split.train_indices).isdisjoint(split.holdout_indices)
    # Stationary phase (frames 0..89, 3.0 s) should admit far fewer than 90/6 = 15 keyframes.
    stationary_train: list[int] = [i for i in split.train_indices if i < 90]
    moving_train: list[int] = [i for i in split.train_indices if i >= 90]
    assert len(stationary_train) <= 3
    assert len(moving_train) >= 10
    # Holdouts lie strictly on the moving segment (0.02..0.98 of total arc length).
    assert all(i >= 90 for i in split.holdout_indices)


def test_manifest_and_prep_meta_serde_round_trip() -> None:
    camera: CameraCalibConfig = CameraCalibConfig("pinhole", 544, 448, 207.5, 207.5, 272.0, 224.0)
    frame: Frame = Frame(
        frame_id=0,
        seq_index=0,
        timestamp_ns=1_000_000,
        split="train",
        image_path="images/000000.png",
        depth_path="depth_las2s/000000.png",
        world_T_cam=np.eye(4, dtype=np.float64).reshape(-1).tolist(),
        pose_source="k1-slam-rs-3fecc1662",
    )
    manifest: Manifest = Manifest(
        dataset="soak",
        camera=camera,
        baseline_m=0.07,
        pose_source="k1-slam-rs-3fecc1662",
        depth_source="las2s",
        num_train=1,
        num_holdout=0,
        frames=[frame],
    )
    encoded: str = to_json(manifest)
    assert from_json(Manifest, encoded) == manifest
    with pytest.raises(SerdeError):
        from_json(Manifest, encoded[:-1] + ',"extra":1}')

    meta: ExoegoPrepMeta = ExoegoPrepMeta(
        rrd_path="/tmp/soak.rrd",
        dataset="soak",
        width=544,
        height=448,
        fx=207.5,
        baseline_mm=70.0,
        duration_s=10.0,
        total_decoded_frames=300,
        num_train=30,
        num_holdout=10,
        depth_source="las2s",
        mean_depth_valid_pct=82.5,
    )
    assert from_json(ExoegoPrepMeta, to_json(meta)) == meta
