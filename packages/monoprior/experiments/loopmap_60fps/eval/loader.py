"""Neon-owned catalog & K1 RRD clip loader for LoopMap / Memor evaluation.

Reads RGB frames, camera-to-world GT poses (OpenCV RDF), and optional GT depth
directly from the local Rerun catalog or K1 RRD file without writing npz/npy.
Astra may NEVER edit this file; its SHA256 is recorded in STATUS.md.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from rerun.chunk import RrdReader
from scipy.spatial.transform import Rotation
from simplecv.catalog_calibration import (
    CatalogCameraCalibration,
    RigPoses,
    read_camera_models,
    read_rig_poses,
    read_static_transform,
)
from simplecv.catalog_video_codec import decode_on_cpu
from simplecv.catalog_video_reader import CatalogVideoReader, read_video_indexes
from simplecv.depth_video import depth_meters, iter_depth_codes, read_catalog_depth_video


@dataclass(slots=True)
class LoadedClip:
    """One loaded evaluation clip in host RAM (OpenCV RDF camera-to-world poses)."""

    name: str
    rgb_frames: list[np.ndarray]
    timestamps_ns: np.ndarray
    gt_c2w: np.ndarray | None
    gt_depths: np.ndarray | None
    depth_max_m: float


def _rig_poses_to_matrices(rp: RigPoses) -> np.ndarray:
    """Convert RigPoses (world_T_rig) to (N, 4, 4) float64 matrices."""
    return rp.world_from_rig()


def _nearest_indices(source_ts: np.ndarray, query_ts: np.ndarray, max_diff_ns: int = 50_000_000) -> np.ndarray:
    """Find nearest index in sorted source_ts for each timestamp in query_ts."""
    idx = np.searchsorted(source_ts, query_ts)
    idx_left = np.clip(idx - 1, 0, source_ts.size - 1)
    idx_right = np.clip(idx, 0, source_ts.size - 1)
    d_left = np.abs(source_ts[idx_left] - query_ts)
    d_right = np.abs(source_ts[idx_right] - query_ts)
    best = np.where(d_left <= d_right, idx_left, idx_right)
    max_err = int(np.max(np.abs(source_ts[best] - query_ts)))
    if max_err > max_diff_ns:
        raise ValueError(f"Timestamp alignment error {max_err / 1e6:.2f} ms exceeds {max_diff_ns / 1e6:.1f} ms")
    return best


def _build_undistort_maps(cal: CatalogCameraCalibration) -> tuple[np.ndarray, np.ndarray] | None:
    """Build cv2 remap tables for distorted pinhole/fisheye cameras."""
    if cal.distortion is None:
        return None
    intri = cal.pinhole.intrinsics
    w, h = int(intri.width), int(intri.height)
    k = np.array(
        [[intri.fl_x, 0.0, intri.cx], [0.0, intri.fl_y, intri.cy], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    model = cal.distortion.model
    coeffs = np.asarray(cal.distortion.coefficients, dtype=np.float64)
    if model == "brown_conrady":
        d = coeffs[:5]
        new_k, _ = cv2.getOptimalNewCameraMatrix(k, d, (w, h), alpha=0.0, newImgSize=(w, h))
        return cv2.initUndistortRectifyMap(k, d, np.eye(3), new_k, (w, h), cv2.CV_32FC1)
    if model == "kannala_brandt":
        d = coeffs[:4]
        new_k = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(k, d, (w, h), np.eye(3), balance=0.0)
        return cv2.fisheye.initUndistortRectifyMap(k, d, np.eye(3), new_k, (w, h), cv2.CV_32FC1)
    raise ValueError(f"Unsupported distortion model: {model!r}")


def _read_rig_T_cam(ds: rr.catalog.DatasetEntry, seg_id: str, camera_entity: str) -> np.ndarray:
    """Read static rig_T_cam (4x4 float64) for camera_entity; defaults to identity if absent."""
    view = ds.filter_segments([seg_id]).filter_contents([camera_entity])
    table = view.reader(index=None).to_arrow_table()
    # read_static_transform returns (child_R_parent, child_t_parent) = cam_T_rig.
    cam_T_rig_rt = read_static_transform(table, camera_entity)
    if cam_T_rig_rt is None:
        return np.eye(4, dtype=np.float64)
    cam_R_rig, cam_t_rig = cam_T_rig_rt
    rig_T_cam = np.eye(4, dtype=np.float64)
    rig_T_cam[:3, :3] = cam_R_rig.T
    rig_T_cam[:3, 3] = -(cam_R_rig.T @ cam_t_rig)
    return rig_T_cam


def _load_catalog_clip(client: rr.catalog.CatalogClient, spec: dict[str, Any], *, load_gt: bool = True) -> LoadedClip:
    ds = client.get_dataset(spec["dataset"])
    seg_id: str = spec["segment_id"]
    timeline: str = spec["timeline"]
    video_entity: str = spec["video_entity"]
    camera_entity: str = spec["camera_entity"]
    rig_entity: str = spec["rig_entity"]
    start_frame: int = int(spec["start_frame"])
    stride: int = int(spec["stride"])
    num_frames: int = int(spec["num_frames"])

    streams = read_video_indexes(ds, [seg_id], [video_entity], timeline)[seg_id]
    reader = CatalogVideoReader(ds, seg_id, streams, timeline=timeline)
    stream_idx = reader.streams[0]
    total_avail = int(stream_idx.t_ns.shape[0])
    wanted = [start_frame + i * stride for i in range(num_frames)]
    if wanted[-1] >= total_avail:
        raise ValueError(
            f"Clip {spec['name']}: requested frame {wanted[-1]} >= available {total_avail}"
        )

    undistort_maps: tuple[np.ndarray, np.ndarray] | None = None
    if spec.get("undistort", False):
        cal = read_camera_models(ds, seg_id, [camera_entity])[camera_entity]
        undistort_maps = _build_undistort_maps(cal)

    # Decode only the chunks covering wanted frame indices via PyAV (no torchcodec needed).
    wanted_by_chunk: dict[int, list[tuple[int, int]]] = {}
    for out_i, frame_i in enumerate(wanted):
        chunk_id = reader.chunk_of(0, frame_i)
        wanted_by_chunk.setdefault(chunk_id, []).append((out_i, frame_i))

    rgb_by_out: dict[int, np.ndarray] = {}
    frame_times_ns = np.empty(num_frames, dtype=np.int64)
    for chunk_id, items in sorted(wanted_by_chunk.items()):
        chunk = reader.packets(chunk_id)
        pkt = chunk.streams[0]
        local_targets = {frame_i - pkt.first: (out_i, frame_i) for out_i, frame_i in items}
        max_local = max(local_targets)
        for local_i, av_frame in enumerate(decode_on_cpu(pkt.samples[: max_local + 1], stream_idx.codec, threads=4)):
            if local_i in local_targets:
                out_i, frame_i = local_targets[local_i]
                frame_rgb = av_frame.to_ndarray(format="rgb24")
                if undistort_maps is not None:
                    frame_rgb = cv2.remap(frame_rgb, undistort_maps[0], undistort_maps[1], interpolation=cv2.INTER_LINEAR)
                rgb_by_out[out_i] = np.ascontiguousarray(frame_rgb)
                frame_times_ns[out_i] = int(stream_idx.t_ns[frame_i])
    rgb_frames = [rgb_by_out[i] for i in range(num_frames)]

    gt_c2w: np.ndarray | None = None
    gt_depths: np.ndarray | None = None
    if load_gt:
        view = ds.filter_segments([seg_id])
        rp = read_rig_poses(view, rig_entity, timeline)
        if rp.t_ns.shape[0] == 0:
            raise ValueError(f"Clip {spec['name']}: no rig poses found at {rig_entity}")
        pose_idx = _nearest_indices(rp.t_ns, frame_times_ns)
        world_T_rig = _rig_poses_to_matrices(rp)[pose_idx]
        rig_T_cam = _read_rig_T_cam(ds, seg_id, camera_entity)
        gt_c2w = np.matmul(world_T_rig, rig_T_cam[None, :, :])

        if spec.get("has_gt_depth", False) and spec.get("depth_entity"):
            dv = read_catalog_depth_video(view, spec["depth_entity"], timeline)
            depth_idx = _nearest_indices(dv.times_ns, frame_times_ns)
            needed_max = int(depth_idx.max())
            wanted_set = set(int(x) for x in depth_idx)
            decoded_by_idx: dict[int, np.ndarray] = {}
            for d_i, codes in enumerate(iter_depth_codes(dv.samples[: needed_max + 1], threads=4)):
                if d_i in wanted_set:
                    decoded_by_idx[d_i] = depth_meters(codes, dv.meter)
            gt_depths = np.stack([decoded_by_idx[int(k)] for k in depth_idx], axis=0)

    return LoadedClip(
        name=spec["name"],
        rgb_frames=rgb_frames,
        timestamps_ns=frame_times_ns,
        gt_c2w=gt_c2w,
        gt_depths=gt_depths,
        depth_max_m=float(spec.get("depth_max_m") or 10.0),
    )


def _load_k1_rrd_clip(spec: dict[str, Any], *, load_gt: bool = True) -> LoadedClip:
    rrd_path = Path(spec["rrd_path"])
    video_entity: str = spec["video_entity"]
    pose_entity: str = spec["pose_entity"]
    start_frame: int = int(spec["start_frame"])
    stride: int = int(spec["stride"])
    num_frames: int = int(spec["num_frames"])

    img_rows: list[tuple[int, bytes]] = []
    pose_ts: list[int] = []
    pose_t: list[list[float]] = []
    pose_q: list[list[float]] = []

    for chunk in RrdReader(rrd_path).stream():
        if chunk.entity_path == video_entity:
            rb = chunk.to_record_batch()
            if "EncodedImage:blob" not in rb.schema.names:
                continue
            ts_list = rb.column("video_time").cast(pa.int64()).to_pylist()
            blobs = rb.column("EncodedImage:blob").to_pylist()
            for ts, blob in zip(ts_list, blobs, strict=True):
                if ts is not None and blob is not None:
                    raw = bytes(blob[0]) if isinstance(blob, list) else bytes(blob)
                    img_rows.append((int(ts), raw))
        elif load_gt and chunk.entity_path == pose_entity:
            rb = chunk.to_record_batch()
            if "Transform3D:translation" not in rb.schema.names or "Transform3D:quaternion" not in rb.schema.names:
                continue
            ts_list = rb.column("video_time").cast(pa.int64()).to_pylist()
            t_list = rb.column("Transform3D:translation").to_pylist()
            q_list = rb.column("Transform3D:quaternion").to_pylist()
            for ts, tv, qv in zip(ts_list, t_list, q_list, strict=True):
                if ts is not None and tv is not None and qv is not None:
                    pose_ts.append(int(ts))
                    pose_t.append(list(tv[0]))
                    pose_q.append(list(qv[0]))

    img_rows.sort(key=lambda x: x[0])
    wanted = [start_frame + i * stride for i in range(num_frames)]
    if wanted[-1] >= len(img_rows):
        raise ValueError(f"K1 clip: requested frame {wanted[-1]} >= {len(img_rows)}")

    rgb_frames: list[np.ndarray] = []
    frame_times_ns = np.empty(num_frames, dtype=np.int64)
    for out_i, frame_i in enumerate(wanted):
        ts, raw = img_rows[frame_i]
        buf = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Failed to decode K1 image at index {frame_i}")
        rgb_frames.append(np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
        frame_times_ns[out_i] = ts

    gt_c2w: np.ndarray | None = None
    if load_gt and pose_ts:
        order = np.argsort(pose_ts)
        p_ts = np.asarray(pose_ts, dtype=np.int64)[order]
        p_t = np.asarray(pose_t, dtype=np.float64)[order]
        p_q = np.asarray(pose_q, dtype=np.float64)[order]
        p_idx = _nearest_indices(p_ts, frame_times_ns)
        gt_c2w = np.broadcast_to(np.eye(4, dtype=np.float64), (num_frames, 4, 4)).copy()
        gt_c2w[:, :3, :3] = Rotation.from_quat(p_q[p_idx]).as_matrix()
        gt_c2w[:, :3, 3] = p_t[p_idx]

    return LoadedClip(
        name=spec["name"],
        rgb_frames=rgb_frames,
        timestamps_ns=frame_times_ns,
        gt_c2w=gt_c2w,
        gt_depths=None,
        depth_max_m=10.0,
    )


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_clip(spec: dict[str, Any], *, catalog_url: str, load_gt: bool = True) -> LoadedClip:
    if spec["source"] == "catalog":
        client = rr.catalog.CatalogClient(catalog_url)
        return _load_catalog_clip(client, spec, load_gt=load_gt)
    if spec["source"] == "rrd":
        return _load_k1_rrd_clip(spec, load_gt=load_gt)
    raise ValueError(f"Unknown clip source: {spec['source']!r}")
