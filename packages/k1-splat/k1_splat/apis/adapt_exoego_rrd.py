"""Adapt a K1 `exoego:v2` Rerun `.rrd` recording into a `k1-splat` dataset directory.

Reads static `Pinhole` intrinsics and `rig_T_cam` extrinsics, temporal `/world/rig_00`
`slam-rs` poses, and H.265 left/right video (plus optional 10-bit H.265 `DepthVideoStream`)
from an `exoego:v2` recording. Produces a `k1-splat` `manifest.json` with decoded left RGB
frames and metric uint16-mm depth maps from either LAS2-S (`--depth-source las2s`, sharpest
unquantized depth) or the logged 10-bit H.265 depth stream (`--depth-source logged`, CPU-only).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from jaxtyping import Float64, Int64, UInt8, UInt16
from serde.json import to_json

from k1_splat.config import CameraCalibConfig
from k1_splat.manifest import ExoegoPrepMeta, Frame, Manifest, decode_video_samples

POSE_SOURCE: str = "k1-slam-rs-3fecc1662"


@dataclass(frozen=True, slots=True)
class AdaptExoegoConfig:
    """Configuration for adapting a K1 `exoego:v2` `.rrd` into a `k1-splat` dataset."""

    rrd_path: Path
    """Input K1 `exoego:v2` `.rrd` recording path."""
    out_dir: Path
    """Output directory for `manifest.json`, `images/`, and depth PNGs (place on NAS scratch)."""
    depth_source: Literal["las2s", "logged"] = "las2s"
    """Depth source: `las2s` runs LAS2-S stereo on decoded L/R frames; `logged` decodes the 10-bit H.265 DepthVideoStream."""
    train_stride: int = 6
    """Frame stride for training keyframes during motion (6 at 30 fps = 5 Hz)."""
    min_motion_m: float = 0.04
    """Minimum camera translation (m) to admit consecutive keyframes before `max_idle_s`."""
    min_rot_deg: float = 3.0
    """Minimum camera rotation (deg) to admit consecutive keyframes before `max_idle_s`."""
    max_idle_s: float = 1.5
    """Maximum gap (s) between keyframes while stationary so live replay keeps flowing."""
    holdout_count: int = 40
    """Number of evenly-spaced unseen holdout frames selected along the moving trajectory."""
    max_depth_m: float = 12.0
    """Maximum valid stereo depth in meters."""
    min_depth_m: float = 0.20
    """Minimum valid stereo depth in meters."""
    device: Literal["cpu", "cuda"] = "cuda"
    """Torch device for `--depth-source las2s` (e.g. `cuda` or `cpu`)."""


@dataclass(frozen=True, slots=True)
class ExoegoStreams:
    """Decoded calibration, camera poses, and video streams read from an `exoego:v2` `.rrd`."""

    camera: CameraCalibConfig
    """Left camera pinhole calibration."""
    baseline_m: float
    """Stereo baseline in meters."""
    depth_meter: float
    """Logged `DepthVideoStream` scale in codes per meter."""
    vid0_ts: Int64[np.ndarray, "n"]
    """Sorted left video timestamps in nanoseconds."""
    left_imgs: list[UInt8[np.ndarray, "h w 3"]]
    """Decoded left RGB frames."""
    right_imgs: list[UInt8[np.ndarray, "h w 3"]]
    """Decoded right RGB frames."""
    dep_raw: list[tuple[int, bytes]]
    """Sorted `(timestamp_ns, hevc_packet)` pairs for logged 10-bit depth."""
    cam0_poses: dict[int, Float64[np.ndarray, "4 4"]]
    """Matched `world_T_cam0` poses keyed by left frame index."""
    right_match: dict[int, int]
    """Nearest right frame index keyed by left frame index."""


@dataclass(frozen=True, slots=True)
class KeyframeSplit:
    """Disjoint train and holdout frame index selections."""

    train_indices: list[int]
    """Motion-thinned training keyframe indices."""
    holdout_indices: list[int]
    """Arc-length-spaced unseen holdout frame indices."""


def _se3_from_trans_quat_xyzw(trans: list[float], quat_xyzw: list[float]) -> Float64[np.ndarray, "4 4"]:
    """Build a 4x4 homogeneous transform from translation `[tx, ty, tz]` and `[qx, qy, qz, qw]`."""
    from scipy.spatial.transform import Rotation

    mat: Float64[np.ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    mat[:3, 3] = np.asarray(trans, dtype=np.float64)
    return mat


def _decode_hevc_depth_10bit(
    samples: list[bytes],
    meter: float,
    min_m: float,
    max_m: float,
) -> list[UInt16[np.ndarray, "h w"]]:
    """Decode 10-bit HEVC `DepthVideoStream` samples into uint16 millimeter depth maps."""
    depths: list[UInt16[np.ndarray, "h w"]] = []
    for raw_frame in decode_video_samples(samples, "hevc", "gray16le"):
        # 10-bit Main10 decoded as gray16le stores 10-bit codes in high bits (<< 6).
        raw16: UInt16[np.ndarray, "h w"] = np.asarray(raw_frame, dtype=np.uint16)
        codes: Float64[np.ndarray, "h w"] = raw16.astype(np.float64) / 64.0
        depth_m: Float64[np.ndarray, "h w"] = codes / meter
        valid = (depth_m >= min_m) & (depth_m <= max_m)
        mm: UInt16[np.ndarray, "h w"] = np.where(valid, np.clip(np.round(depth_m * 1000.0), 0.0, 65535.0), 0.0).astype(np.uint16)
        depths.append(mm)
    return depths


def _select_arc_length_holdouts(
    eligible_indices: list[int],
    cam_positions: Float64[np.ndarray, "n 3"],
    n_holdout: int,
) -> list[int]:
    """Select `n_holdout` unseen holdout indices at equal arc length along the moving path."""
    pts: Float64[np.ndarray, "m 3"] = cam_positions[eligible_indices]
    seg: Float64[np.ndarray, "m_1"] = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum: Float64[np.ndarray, "m"] = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(seg)])
    total: float = float(cum[-1])
    if total < 1e-4:
        lin = np.linspace(0, len(eligible_indices) - 1, n_holdout, dtype=int)
        return sorted({eligible_indices[int(i)] for i in lin})
    targets: Float64[np.ndarray, "k"] = np.linspace(0.02 * total, 0.98 * total, n_holdout)
    chosen: set[int] = set()
    result: list[int] = []
    for target in targets:
        order = np.argsort(np.abs(cum - target))
        for rank in order:
            idx: int = eligible_indices[int(rank)]
            if idx not in chosen:
                chosen.add(idx)
                result.append(idx)
                break
    result.sort()
    return result


def select_keyframes(
    eligible: list[int],
    timestamps_ns: Int64[np.ndarray, "n"],
    cam0_poses: dict[int, Float64[np.ndarray, "4 4"]],
    *,
    train_stride: int = 6,
    min_motion_m: float = 0.04,
    min_rot_deg: float = 3.0,
    max_idle_s: float = 1.5,
    holdout_count: int = 40,
) -> KeyframeSplit:
    """Split matched frames into arc-length holdouts and motion-thinned training keyframes."""
    if not eligible:
        raise ValueError("Expected at least one matched frame")
    cam_positions: Float64[np.ndarray, "n 3"] = np.zeros((len(timestamps_ns), 3), dtype=np.float64)
    for idx in eligible:
        cam_positions[idx] = cam0_poses[idx][:3, 3]

    holdout_indices: list[int] = _select_arc_length_holdouts(eligible, cam_positions, holdout_count)
    holdout_set: set[int] = set(holdout_indices)
    # Keep full stride cadence while moving and cap stationary warm-up so it does not exhaust the splat budget.
    train_indices: list[int] = []
    last_t: int | None = None
    last_pose: Float64[np.ndarray, "4 4"] | None = None
    for idx in eligible[::train_stride]:
        if idx in holdout_set:
            continue
        cur_t: int = int(timestamps_ns[idx])
        cur_pose: Float64[np.ndarray, "4 4"] = cam0_poses[idx]
        if last_pose is None or last_t is None:
            train_indices.append(idx)
            last_t, last_pose = cur_t, cur_pose
            continue
        dt_s: float = (cur_t - last_t) / 1e9
        trans_m: float = float(np.linalg.norm(cur_pose[:3, 3] - last_pose[:3, 3]))
        rel_r: Float64[np.ndarray, "3 3"] = last_pose[:3, :3].T @ cur_pose[:3, :3]
        cos_a: float = float(np.clip((np.trace(rel_r) - 1.0) * 0.5, -1.0, 1.0))
        rot_deg: float = math.degrees(math.acos(cos_a))
        if trans_m >= min_motion_m or rot_deg >= min_rot_deg or dt_s >= max_idle_s:
            train_indices.append(idx)
            last_t, last_pose = cur_t, cur_pose
    if set(train_indices) & holdout_set:
        raise ValueError("Train and holdout frame sets must be disjoint")
    return KeyframeSplit(train_indices=train_indices, holdout_indices=holdout_indices)


def read_streams(rrd_path: Path) -> ExoegoStreams:
    """Read static calibration, SLAM poses, and decoded HEVC stereo frames from an `exoego:v2` `.rrd`."""
    import rerun.chunk as rrc

    cam0_k: list[float] | None = None
    cam0_res: list[float] | None = None
    rig_t_cam0: Float64[np.ndarray, "4 4"] | None = None
    rig_t_cam1: Float64[np.ndarray, "4 4"] | None = None
    depth_meter: float = 125.0

    poses_raw: list[tuple[int, list[float], list[float]]] = []
    vid0_raw: list[tuple[int, bytes]] = []
    vid1_raw: list[tuple[int, bytes]] = []
    dep_raw: list[tuple[int, bytes]] = []

    for ch in rrc.RrdReader(str(rrd_path)).stream():
        ent: str = ch.entity_path
        rb = ch.to_record_batch()
        cols: list[str] = rb.schema.names
        if ent == "/world/rig_00/cam_00/pinhole":
            if "Pinhole:image_from_camera" in cols:
                cam0_k = list(rb["Pinhole:image_from_camera"][0].as_py()[0])
            if "Pinhole:resolution" in cols:
                cam0_res = list(rb["Pinhole:resolution"][0].as_py()[0])
        elif ent == "/world/rig_00/cam_00" and "Transform3D:translation" in cols:
            rig_t_cam0 = _se3_from_trans_quat_xyzw(
                rb["Transform3D:translation"][0].as_py()[0],
                rb["Transform3D:quaternion"][0].as_py()[0],
            )
        elif ent == "/world/rig_00/cam_01" and "Transform3D:translation" in cols:
            rig_t_cam1 = _se3_from_trans_quat_xyzw(
                rb["Transform3D:translation"][0].as_py()[0],
                rb["Transform3D:quaternion"][0].as_py()[0],
            )
        elif ent == "/world/rig_00/cam_00/pinhole/depth":
            if "DepthVideoStream:meter" in cols:
                m_val = rb["DepthVideoStream:meter"][0].as_py()
                if m_val:
                    depth_meter = float(m_val[0])
            if "DepthVideoStream:sample" in cols:
                tcol = "video_time" if "video_time" in cols else "robot_time"
                ts_list = rb[tcol].cast("int64").to_pylist()
                s_list = rb["DepthVideoStream:sample"].to_pylist()
                for t_ns, row in zip(ts_list, s_list, strict=True):
                    if row is not None:
                        dep_raw.append((int(t_ns), bytes(row[0])))
        elif ent == "/world/rig_00" and "Transform3D:translation" in cols:
            tcol = "video_time" if "video_time" in cols else "robot_time"
            ts_list = rb[tcol].cast("int64").to_pylist()
            tr_list = rb["Transform3D:translation"].to_pylist()
            qu_list = rb["Transform3D:quaternion"].to_pylist()
            for t_ns, tr, qu in zip(ts_list, tr_list, qu_list, strict=True):
                if tr is not None and qu is not None:
                    poses_raw.append((int(t_ns), list(tr[0]), list(qu[0])))
        elif ent == "/world/rig_00/cam_00/pinhole/video" and "VideoStream:sample" in cols:
            tcol = "video_time" if "video_time" in cols else "robot_time"
            ts_list = rb[tcol].cast("int64").to_pylist()
            s_list = rb["VideoStream:sample"].to_pylist()
            for t_ns, row in zip(ts_list, s_list, strict=True):
                if row is not None:
                    vid0_raw.append((int(t_ns), bytes(row[0])))
        elif ent == "/world/rig_00/cam_01/pinhole/video" and "VideoStream:sample" in cols:
            tcol = "video_time" if "video_time" in cols else "robot_time"
            ts_list = rb[tcol].cast("int64").to_pylist()
            s_list = rb["VideoStream:sample"].to_pylist()
            for t_ns, row in zip(ts_list, s_list, strict=True):
                if row is not None:
                    vid1_raw.append((int(t_ns), bytes(row[0])))

    if cam0_k is None or cam0_res is None:
        raise ValueError(f"{rrd_path}: missing cam_00 Pinhole")
    if rig_t_cam0 is None or rig_t_cam1 is None:
        raise ValueError(f"{rrd_path}: missing rig_T_cam0/cam1")

    # Rerun stores Pinhole.image_from_camera in column-major order: [fx, 0, 0, 0, fy, 0, cx, cy, 1].
    camera: CameraCalibConfig = CameraCalibConfig(
        camera_model="pinhole",
        width=round(cam0_res[0]),
        height=round(cam0_res[1]),
        fx=float(cam0_k[0]),
        fy=float(cam0_k[4]),
        cx=float(cam0_k[6]),
        cy=float(cam0_k[7]),
    )
    baseline_m: float = float(np.linalg.norm(rig_t_cam0[:3, 3] - rig_t_cam1[:3, 3]))

    poses_raw.sort(key=lambda x: x[0])
    vid0_raw.sort(key=lambda x: x[0])
    vid1_raw.sort(key=lambda x: x[0])
    dep_raw.sort(key=lambda x: x[0])

    left_imgs: list[UInt8[np.ndarray, "h w 3"]] = [
        np.asarray(img, dtype=np.uint8) for img in decode_video_samples((s for _, s in vid0_raw), "hevc", "rgb24")
    ]
    right_imgs: list[UInt8[np.ndarray, "h w 3"]] = [
        np.asarray(img, dtype=np.uint8) for img in decode_video_samples((s for _, s in vid1_raw), "hevc", "rgb24")
    ]
    if len(left_imgs) != len(vid0_raw):
        raise ValueError(f"Left decode mismatch {len(left_imgs)} != {len(vid0_raw)}")
    if len(right_imgs) != len(vid1_raw):
        raise ValueError(f"Right decode mismatch {len(right_imgs)} != {len(vid1_raw)}")

    pose_ts: Int64[np.ndarray, "p"] = np.asarray([p[0] for p in poses_raw], dtype=np.int64)
    vid0_ts: Int64[np.ndarray, "n"] = np.asarray([v[0] for v in vid0_raw], dtype=np.int64)
    vid1_ts: Int64[np.ndarray, "m"] = np.asarray([v[0] for v in vid1_raw], dtype=np.int64)

    # Match each left video frame to nearest logged SLAM pose (<15 ms) and right frame (<5 ms).
    cam0_poses: dict[int, Float64[np.ndarray, "4 4"]] = {}
    right_match: dict[int, int] = {}
    for i, t_ns in enumerate(vid0_ts):
        p_idx = int(np.searchsorted(pose_ts, t_ns))
        best_p, best_dp = -1, 15_000_001
        for cand in (p_idx - 1, p_idx):
            if 0 <= cand < len(pose_ts):
                diff = abs(int(pose_ts[cand]) - int(t_ns))
                if diff < best_dp:
                    best_dp, best_p = diff, cand
        if best_p < 0:
            continue
        r_idx = int(np.searchsorted(vid1_ts, t_ns))
        best_r, best_dr = -1, 5_000_001
        for cand in (r_idx - 1, r_idx):
            if 0 <= cand < len(vid1_ts):
                diff = abs(int(vid1_ts[cand]) - int(t_ns))
                if diff < best_dr:
                    best_dr, best_r = diff, cand
        if best_r < 0:
            continue
        world_t_rig: Float64[np.ndarray, "4 4"] = _se3_from_trans_quat_xyzw(poses_raw[best_p][1], poses_raw[best_p][2])
        cam0_poses[i] = world_t_rig @ rig_t_cam0
        right_match[i] = best_r

    return ExoegoStreams(
        camera=camera,
        baseline_m=baseline_m,
        depth_meter=depth_meter,
        vid0_ts=vid0_ts,
        left_imgs=left_imgs,
        right_imgs=right_imgs,
        dep_raw=dep_raw,
        cam0_poses=cam0_poses,
        right_match=right_match,
    )


def write_depth(
    config: AdaptExoegoConfig,
    streams: ExoegoStreams,
    split: KeyframeSplit,
    img_dir: Path,
    dep_dir: Path,
) -> list[float]:
    """Write RGB PNGs for all selected frames and uint16-mm depth PNGs for training keyframes."""
    import cv2

    zero_depth: UInt16[np.ndarray, "h w"] = np.zeros((streams.camera.height, streams.camera.width), dtype=np.uint16)
    cv2.imwrite(str(dep_dir / "zero.png"), zero_depth)

    fx_b: float = streams.camera.fx * streams.baseline_m
    valid_fracs: list[float] = []
    if config.depth_source == "las2s":
        from monopriors.models.stereo_depth.liteanystereo import LiteAnyStereoPredictor

        predictor = LiteAnyStereoPredictor(device=config.device, model_size="s", max_disp=192)
        for idx in split.train_indices:
            l_img: UInt8[np.ndarray, "h w 3"] = streams.left_imgs[idx]
            r_img: UInt8[np.ndarray, "h w 3"] = streams.right_imgs[streams.right_match[idx]]
            cv2.imwrite(str(img_dir / f"{idx:06d}.png"), cv2.cvtColor(l_img, cv2.COLOR_RGB2BGR))
            disp = predictor.infer_disparity(l_img, r_img)
            depth_m = np.where(disp > 0.5, fx_b / np.maximum(disp, 1e-6), 0.0)
            valid = (depth_m >= config.min_depth_m) & (depth_m <= config.max_depth_m)
            d_mm: UInt16[np.ndarray, "h w"] = np.where(valid, np.clip(np.round(depth_m * 1000.0), 0.0, 65535.0), 0.0).astype(np.uint16)
            cv2.imwrite(str(dep_dir / f"{idx:06d}.png"), d_mm)
            valid_fracs.append(float((d_mm > 0).mean()))
    else:
        dep_imgs: list[UInt16[np.ndarray, "h w"]] = _decode_hevc_depth_10bit(
            [s for _, s in streams.dep_raw],
            streams.depth_meter,
            config.min_depth_m,
            config.max_depth_m,
        )
        dep_ts: Int64[np.ndarray, "d"] = np.asarray([d[0] for d in streams.dep_raw], dtype=np.int64)
        for idx in split.train_indices:
            cv2.imwrite(str(img_dir / f"{idx:06d}.png"), cv2.cvtColor(streams.left_imgs[idx], cv2.COLOR_RGB2BGR))
            t_ns = int(streams.vid0_ts[idx])
            k = int(np.searchsorted(dep_ts, t_ns))
            best_d, best_dt = 0, 10**12
            for cand in (k - 1, k):
                if 0 <= cand < len(dep_ts):
                    diff = abs(int(dep_ts[cand]) - t_ns)
                    if diff < best_dt:
                        best_dt, best_d = diff, cand
            d_mm = dep_imgs[best_d]
            cv2.imwrite(str(dep_dir / f"{idx:06d}.png"), d_mm)
            valid_fracs.append(float((d_mm > 0).mean()))

    for idx in split.holdout_indices:
        cv2.imwrite(str(img_dir / f"{idx:06d}.png"), cv2.cvtColor(streams.left_imgs[idx], cv2.COLOR_RGB2BGR))
    return valid_fracs


def write_manifest(
    config: AdaptExoegoConfig,
    streams: ExoegoStreams,
    split: KeyframeSplit,
    dep_subdir: str,
    valid_fracs: list[float],
) -> ExoegoPrepMeta:
    """Serialize `manifest.json` and `prep_meta.json` via typed `@serde` records."""
    train_items: list[tuple[int, Literal["train", "holdout"]]] = [(i, "train") for i in split.train_indices]
    holdout_items: list[tuple[int, Literal["train", "holdout"]]] = [(i, "holdout") for i in split.holdout_indices]
    all_items: list[tuple[int, Literal["train", "holdout"]]] = sorted(
        train_items + holdout_items,
        key=lambda x: x[0],
    )
    records: list[Frame] = [
        Frame(
            frame_id=idx,
            seq_index=seq_i,
            timestamp_ns=int(streams.vid0_ts[idx]),
            split=frame_split,
            image_path=f"images/{idx:06d}.png",
            depth_path=f"{dep_subdir}/{idx:06d}.png" if frame_split == "train" else f"{dep_subdir}/zero.png",
            world_T_cam=streams.cam0_poses[idx].reshape(-1).tolist(),
            pose_source=POSE_SOURCE,
        )
        for seq_i, (idx, frame_split) in enumerate(all_items)
    ]
    manifest: Manifest = Manifest(
        dataset=config.rrd_path.stem,
        camera=streams.camera,
        baseline_m=streams.baseline_m,
        pose_source=POSE_SOURCE,
        depth_source=config.depth_source,
        num_train=len(split.train_indices),
        num_holdout=len(split.holdout_indices),
        frames=records,
    )
    (config.out_dir / "manifest.json").write_text(to_json(manifest, indent=2) + "\n")

    eligible: list[int] = sorted(streams.cam0_poses.keys())
    dur_s: float = float((streams.vid0_ts[eligible[-1]] - streams.vid0_ts[eligible[0]]) / 1e9)
    meta: ExoegoPrepMeta = ExoegoPrepMeta(
        rrd_path=str(config.rrd_path),
        dataset=config.rrd_path.stem,
        width=streams.camera.width,
        height=streams.camera.height,
        fx=round(streams.camera.fx, 4),
        baseline_mm=round(streams.baseline_m * 1000.0, 3),
        duration_s=round(dur_s, 2),
        total_decoded_frames=len(streams.left_imgs),
        num_train=len(split.train_indices),
        num_holdout=len(split.holdout_indices),
        depth_source=config.depth_source,
        mean_depth_valid_pct=round(float(np.mean(valid_fracs)) * 100.0, 2) if valid_fracs else 0.0,
    )
    meta_json: str = to_json(meta, indent=2)
    (config.out_dir / "prep_meta.json").write_text(meta_json + "\n")
    print(meta_json)
    return meta


def main(config: AdaptExoegoConfig) -> ExoegoPrepMeta:
    """Extract frames, poses, and metric stereo depth from an `exoego:v2` `.rrd`."""
    config.out_dir.mkdir(parents=True, exist_ok=True)
    img_dir: Path = config.out_dir / "images"
    dep_subdir: str = f"depth_{config.depth_source}"
    dep_dir: Path = config.out_dir / dep_subdir
    img_dir.mkdir(exist_ok=True)
    dep_dir.mkdir(exist_ok=True)

    streams: ExoegoStreams = read_streams(config.rrd_path)
    eligible: list[int] = sorted(streams.cam0_poses.keys())
    split: KeyframeSplit = select_keyframes(
        eligible,
        streams.vid0_ts,
        streams.cam0_poses,
        train_stride=config.train_stride,
        min_motion_m=config.min_motion_m,
        min_rot_deg=config.min_rot_deg,
        max_idle_s=config.max_idle_s,
        holdout_count=config.holdout_count,
    )
    valid_fracs: list[float] = write_depth(config, streams, split, img_dir, dep_dir)
    return write_manifest(config, streams, split, dep_subdir, valid_fracs)
