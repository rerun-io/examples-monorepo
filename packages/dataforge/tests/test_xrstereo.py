"""Unit and round-trip tests for the XRStereo dataforge dataset."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import depth_png
import numpy as np
import pytest
import rerun as rr
import rerun.chunk as rrc
from conftest import assert_raw_root_guarded  # pyrefly: ignore[missing-import]
from jaxtyping import Float32, Float64, UInt8, UInt16
from numpy import ndarray


def _make_synthetic_shard(tar_path: Path, seq_ids: list[str], *, width: int = 1024, height: int = 1024) -> None:
    """Build a synthetic XRStereo tar shard with deterministic RGB, float16 disparity, calibration and Blender poses."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    with tarfile.open(tar_path, "w") as tf:
        for s_idx, seq_id in enumerate(seq_ids):
            calib: dict[str, float] = {
                "f": 500.0 + 40.0 * s_idx,
                "cx": width / 2.0 - 0.5,
                "cy": height / 2.0 - 0.5,
                "baseline_m": 0.06 + 0.01 * s_idx,
            }
            calib_bytes: bytes = json.dumps(calib).encode("utf-8")
            info = tarfile.TarInfo(f"sequences/{seq_id}/calibration.json")
            info.size = len(calib_bytes)
            tf.addfile(info, io.BytesIO(calib_bytes))

            poses: Float64[ndarray, "5 4 4"] = np.broadcast_to(np.eye(4, dtype=np.float64), (5, 4, 4)).copy()
            for fi in range(5):
                poses[fi, 0, 3] = 0.1 * fi + s_idx
            pose_buf = io.BytesIO()
            np.save(pose_buf, poses)
            pose_bytes: bytes = pose_buf.getvalue()
            pinfo = tarfile.TarInfo(f"sequences/{seq_id}/poses_left.npy")
            pinfo.size = len(pose_bytes)
            tf.addfile(pinfo, io.BytesIO(pose_bytes))

            # Smooth synthetic disparity field in [5, 160] px with an invalid sky strip at top.
            xs: Float32[ndarray, "1 w"] = np.linspace(10.0, 120.0, width, dtype=np.float32)[None, :]
            ys: Float32[ndarray, "h 1"] = np.linspace(0.5, 1.2, height, dtype=np.float32)[:, None]
            disp_base: Float32[ndarray, "h w"] = (xs * ys).astype(np.float32)
            disp_base[:64, :] = 0.0

            for fi in range(5):
                img_l: UInt8[ndarray, "h w 3"] = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
                img_r: UInt8[ndarray, "h w 3"] = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
                disp_l: ndarray = (disp_base + fi).astype(np.float16)
                disp_r: ndarray = (disp_base + fi + 0.5).astype(np.float16)
                disp_l[:64, :] = np.float16(0.0)
                disp_r[:64, :] = np.float16(0.0)
                npz_buf = io.BytesIO()
                np.savez(npz_buf, image_left=img_l, image_right=img_r, disparity_left=disp_l, disparity_right=disp_r)
                npz_bytes: bytes = npz_buf.getvalue()
                ninfo = tarfile.TarInfo(f"sequences/{seq_id}/frame_{fi:04d}.npz")
                ninfo.size = len(npz_bytes)
                tf.addfile(ninfo, io.BytesIO(npz_bytes))


def test_disparity_depth_roundtrip_meets_subpixel_threshold() -> None:
    from dataforge.datasets.xrstereo import DEPTH_METER, depth_u16_to_disparity, disparity_to_depth_u16

    rng = np.random.default_rng(0)
    disp_gt: Float32[ndarray, "64 64"] = rng.uniform(5.0, 180.0, size=(64, 64)).astype(np.float32)
    disp_gt[:8, :] = 0.0
    disp_gt[8:10, :] = -1.0

    focal_px: float = 670.0
    baseline_m: float = 0.10
    u16: UInt16[ndarray, "64 64"] = disparity_to_depth_u16(disp_gt, focal_px=focal_px, baseline_m=baseline_m, meter=DEPTH_METER)
    assert np.all(u16[:10, :] == 0)

    disp_rt: Float32[ndarray, "64 64"] = depth_u16_to_disparity(u16, focal_px=focal_px, baseline_m=baseline_m, meter=DEPTH_METER)
    valid = u16 > 0
    err: Float32[ndarray, "n"] = np.abs(disp_rt[valid] - disp_gt[valid])
    assert float(np.quantile(err, 0.99)) <= 0.05


def test_blender_poses_to_opencv_flips_y_and_z_only() -> None:
    from dataforge.datasets.xrstereo import blender_poses_to_opencv

    pose: Float64[ndarray, "1 4 4"] = np.eye(4, dtype=np.float64)[None, :, :]
    pose[0, :3, 3] = [1.0, 2.0, 3.0]
    t_xyz, q_xyzw = blender_poses_to_opencv(pose)
    np.testing.assert_allclose(t_xyz, [[1.0, 2.0, 3.0]])
    # Blender cam (x right, y up, z back) -> OpenCV RDF (x right, y down, z forward) = 180 deg around +x => q = (1, 0, 0, 0)
    np.testing.assert_allclose(np.abs(q_xyzw[0]), [1.0, 0.0, 0.0, 0.0], atol=1e-12)


def test_split_assignment_is_deterministic_and_roughly_two_percent() -> None:
    from dataforge.datasets.xrstereo import is_val_sequence

    val_count: int = sum(is_val_sequence(f"seq_{i:06d}") for i in range(10_000))
    assert 150 <= val_count <= 260
    assert is_val_sequence("seq_000000") == is_val_sequence("seq_000000")


def test_convert_synthetic_shard_and_validate_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataforge import schema
    from dataforge.apis.xrstereo_ingest import validate_segment_rrd
    from dataforge.datasets.xrstereo import (
        DEPTH_METER,
        ShardSplitSource,
        XRStereoConfig,
        XRStereoDataset,
        depth_u16_to_disparity,
        is_val_sequence,
        shard_segment_key,
    )
    from dataforge.identity import SequenceIdentity

    # Pick 1 guaranteed train sequence and 1 guaranteed val sequence.
    train_seq: str = next(f"seq_{i:06d}" for i in range(200) if not is_val_sequence(f"seq_{i:06d}"))
    val_seq: str = next(f"seq_{i:06d}" for i in range(500) if is_val_sequence(f"seq_{i:06d}"))

    raw_root: Path = tmp_path / "raw"
    out_root: Path = tmp_path / "rrd"
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(out_root))
    tar_path: Path = raw_root / "data" / "train-00000-of-00072.tar"
    _make_synthetic_shard(tar_path, [train_seq, val_seq])

    cfg: XRStereoConfig = XRStereoConfig(root=raw_root, encode_threads=2)
    ds: XRStereoDataset = XRStereoDataset(cfg)
    discovered = ds.discover()
    assert len(discovered) == 2

    # Raw-root guard check.
    assert_raw_root_guarded("xrstereo", discovered[0][1], tmp_path, monkeypatch)

    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(out_root))
    for ident, src in discovered:
        out_rrd: Path = ds.convert(ident, src, force=False)
        n_left, n_right = validate_segment_rrd(out_rrd)
        assert n_left == 5 and n_right == 5

    # Read back val RRD and verify split property, baseline, and decoded depth disparity.
    val_ident: SequenceIdentity = SequenceIdentity("xrstereo", (shard_segment_key(0, "val"),))
    val_rrd: Path = ds.targets(val_ident)["base"]
    reader: rrc.RrdReader = rrc.RrdReader(val_rrd)
    store: rrc.LazyStore = reader.store(store=reader.recordings()[0])

    # Check depth round-trip on frame 0 of val_seq (which was s_idx=1 => f=540.0, baseline_m=0.07).
    depth_chunks = [c for c in store.stream().filter(content=[schema.depth_path(0, 0)]).to_chunks() if not c.is_static]
    assert len(depth_chunks) == 1
    batch = depth_chunks[0].to_record_batch()
    blob_col: str = rr.EncodedDepthImage.descriptor_blob().component
    decoded: UInt16[ndarray, "1024 1024"] = depth_png.decode(bytes(batch.column(blob_col)[0][0].as_py()), threads=1)
    assert np.all(decoded[:64, :] == 0)
    disp_rt: Float32[ndarray, "1024 1024"] = depth_u16_to_disparity(decoded, focal_px=540.0, baseline_m=0.07, meter=DEPTH_METER)
    assert float(disp_rt[512, 512]) > 40.0
    assert isinstance(ShardSplitSource(tar_path, 0, "val"), ShardSplitSource)
