"""DMap behind LoopMap: dense matches from LoopMap's own features, then dense bundle adjustment of the cameras.

One LoopMap run gives the starting cameras, the depth and the features DMap matches on, so LoopMap is loaded once. The
result keeps LoopMap's depth, which has more pixels than DMap's and is as accurate per photo, and takes from DMap the
cameras and each photo's depth scale. DMap leaves out photos it cannot link to the others; those keep LoopMap's camera,
moved into the refined world.

Imported only by the ``dmap`` backend: ``recipes/dmap-src`` is installed in the monoprior environments alone.
"""

import gc
import tempfile
import threading
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import dsolve
import numpy as np
import torch
from dmap.ba import DenseInputs
from dmap.config import Camera, Compute, Config
from dmap.matcher.backends.loopmap import LoopMap
from dmap.matcher.weights import REGISTRY, Weights
from dmap.pipeline.frontend import InitGeometry, TrunkTokens
from dmap.pipeline.presets import PipelinePreset
from dmap.pipeline.reconstruct import aligned_start, camera_rows, matched_inputs, photo_headers, register
from dmap.pipeline.resolution import resolve_scene
from dmap.pipeline.scene import FrontEnd, fit_photos, load_front_end
from dmap.pipeline.solve import pose_rows
from dsolve import Camera as DsolveCamera
from dsolve import Gauge, dense
from dsolve.compiler.kernel.backend import cuda_arch, prepare_lowering
from dsolve.factors import CauchyLoss, Pixels, log_depth_prior
from dsolve.geometry import SE3, AnchoredDepth, InvDepth, LogScale, matrix_from_se3_rows, se3_rows_from_matrix
from dsolve.problem import CameraRows, Star
from huggingface_hub import hf_hub_download
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from PIL import Image
from scipy.spatial.transform import Rotation
from torch import Tensor

from monopriors.models.multiview.multiview_predictor import LOOPMAP_CHECKPOINT_REVISION, LOOPMAP_REPO_ID, DMapFocal, UnsupportedPhotosError

RigCalibFocal = Literal["held", "shared", "per-photo"]


def dmap_config(focal: DMapFocal, *, memory: Literal["auto", "default", "lean", "offload"] = "auto", feature_cache_gib: float = 2.0) -> Config:
    """DMap's defaults, except that our cameras are pinholes and a free principal point drifts when there are few photos."""
    return Config(
        camera=Camera(model="PINHOLE", principal_point="held", turn="off", sharing="per-image" if focal == "per-photo" else "auto"),
        compute=Compute(memory=memory, feature_cache_gib=feature_cache_gib),
    )


_UNIFIED_MEM_LOCK = threading.RLock()
_UNIFIED_MEM_DEPTH: int = 0
_UNIFIED_MEM_ORIG: object | None = None


@contextmanager
def unified_memory_mem_get_info(device: torch.device | str = "cuda") -> Generator[None, None, None]:
    """On integrated/unified-memory CUDA devices (e.g. DGX Spark GB10), report cgroup-capped ``MemAvailable``.

    ``torch.cuda.mem_get_info`` returns Linux ``MemFree`` on unified-memory SoCs, ignoring
    tens of GiB of reclaimable page cache and causing DMap/dsolve admission to falsely refuse
    tiny scenes. On discrete GPUs (``is_integrated == 0``) this context manager is a no-op.
    Nested and concurrent entries are serialized with a reference count so the original
    ``torch.cuda.mem_get_info`` is restored cleanly when the last context exits.
    """
    global _UNIFIED_MEM_DEPTH, _UNIFIED_MEM_ORIG

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        yield
        return
    if not torch.cuda.get_device_properties(dev).is_integrated:
        yield
        return

    from dsolve.compiler.host_memory import host_available

    with _UNIFIED_MEM_LOCK:
        if _UNIFIED_MEM_DEPTH == 0:
            orig_fn = torch.cuda.mem_get_info
            _UNIFIED_MEM_ORIG = orig_fn

            def _unified_mem_get_info(device: torch.device | str | int | None = None) -> tuple[int, int]:
                free, total = orig_fn(device)
                queried = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
                if queried.type == "cuda" and torch.cuda.get_device_properties(queried).is_integrated:
                    avail: int = int(host_available())
                    return max(int(free), min(avail, int(total))), int(total)
                return int(free), int(total)

            torch.cuda.mem_get_info = _unified_mem_get_info  # type: ignore[assignment]
        _UNIFIED_MEM_DEPTH += 1

    try:
        yield
    finally:
        with _UNIFIED_MEM_LOCK:
            _UNIFIED_MEM_DEPTH -= 1
            if _UNIFIED_MEM_DEPTH == 0 and _UNIFIED_MEM_ORIG is not None:
                torch.cuda.mem_get_info = _UNIFIED_MEM_ORIG  # type: ignore[assignment]
                _UNIFIED_MEM_ORIG = None


@dataclass(frozen=True, slots=True)
class SceneGeometry:
    """Cameras and depth of every photo in one world of arbitrary scale."""

    world_T_cam: Float64[ndarray, "n 4 4"]
    """OpenCV camera-to-world poses."""
    intrinsics: Float64[ndarray, "n 3 3"]
    """Pinhole intrinsics in pixels of the depth grid; the first pixel's centre is (0.5, 0.5)."""
    depth: Float32[ndarray, "n h w"]
    """LoopMap's depth along the camera axis; the grid covers the whole photo."""
    refined: Bool[ndarray, "n"]
    """Whether DMap solved this camera; False where LoopMap's is kept."""
    loopmap_only: str | None = None
    """Why this is LoopMap's own result, when DMap refined no camera."""


@dataclass(frozen=True, slots=True)
class RefinedCameras:
    """What the bundle adjustment solved, for the photos it kept."""

    views: Int64[ndarray, "k"]
    """Index of each refined photo in the input."""
    world_T_cam: Float64[ndarray, "k 4 4"]
    """OpenCV camera-to-world poses in the refined world."""
    intrinsics: Float64[ndarray, "k 3 3"]
    """Pinhole intrinsics in pixels of LoopMap's depth grid."""
    depth: Float32[ndarray, "k grid_h grid_w"]
    """Solved depth on the match grid; 0 where there is none."""


@dataclass(frozen=True, slots=True)
class RigCalibrationResult:
    """One shared static multi-camera rig solved jointly over multiple synchronized timestamps."""

    world_T_cam: Float64[ndarray, "c 4 4"]
    """Shared OpenCV camera-to-world poses in one up-to-scale world."""
    intrinsics: Float64[ndarray, "c 3 3"]
    """Shared pinhole intrinsics in full image pixels."""
    image_size_wh: Int64[ndarray, "c 2"]
    """Per-camera image dimensions ``(width, height)``."""
    refined: Bool[ndarray, "c"]
    """Whether each camera participated in the multi-timestamp shared-rig BA."""
    num_timestamps: int
    """Number of synchronized timestamps pooled into the shared-rig solve."""
    initial_cost: float
    """Robust objective cost before shared-rig BA."""
    final_cost: float
    """Robust objective cost after shared-rig BA."""


def _umeyama_sim3(
    src: Float64[ndarray, "n 3"],
    dst: Float64[ndarray, "n 3"],
    *,
    src_rots: Float64[ndarray, "n 3 3"] | None = None,
    dst_rots: Float64[ndarray, "n 3 3"] | None = None,
) -> tuple[float, Float64[ndarray, "3 3"], Float64[ndarray, "3"]]:
    """Return ``(s, R, t)`` minimizing ``sum ||s * R @ src_i + t - dst_i||^2``.

    When the camera centres are collinear or a 2-camera stereo pair (rank < 2), camera
    orientations ``src_rots`` / ``dst_rots`` resolve the rotation around the baseline axis.
    """
    mu_s: Float64[ndarray, "3"] = src.mean(axis=0)
    mu_d: Float64[ndarray, "3"] = dst.mean(axis=0)
    xs: Float64[ndarray, "n 3"] = src - mu_s
    xd: Float64[ndarray, "n 3"] = dst - mu_d
    var_s: float = float(np.mean(np.sum(xs * xs, axis=1)))
    var_d: float = float(np.mean(np.sum(xd * xd, axis=1)))
    if var_s < 1e-12 or var_d < 1e-12:
        raise ValueError("degenerate camera centres with zero baseline spread")

    cov: Float64[ndarray, "3 3"] = (xd.T @ xs) / float(len(src))
    u: Float64[ndarray, "3 3"]
    d: Float64[ndarray, "3"]
    vt: Float64[ndarray, "3 3"]
    u, d, vt = np.linalg.svd(cov)
    rank_deficient: bool = len(src) < 3 or float(d[1]) <= 1e-4 * max(float(d[0]), 1e-12)
    if rank_deficient and src_rots is not None and dst_rots is not None:
        # Resolve roll around a stereo/collinear baseline using the camera orientation frames.
        rot_cov: Float64[ndarray, "3 3"] = np.einsum("nij,nkj->ik", dst_rots, src_rots)
        u_r, _, vt_r = np.linalg.svd(rot_cov)
        sign_r: Float64[ndarray, "3 3"] = np.eye(3, dtype=np.float64)
        if float(np.linalg.det(u_r) * np.linalg.det(vt_r)) < 0.0:
            sign_r[2, 2] = -1.0
        rot: Float64[ndarray, "3 3"] = u_r @ sign_r @ vt_r
        scale: float = float(np.sqrt(var_d / var_s))
    else:
        sign: Float64[ndarray, "3 3"] = np.eye(3, dtype=np.float64)
        if float(np.linalg.det(u) * np.linalg.det(vt)) < 0.0:
            sign[2, 2] = -1.0
        rot = u @ sign @ vt
        scale = float(np.trace(np.diag(d) @ sign) / var_s)
        if not np.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"invalid Sim(3) scale {scale}")
    trans: Float64[ndarray, "3"] = mu_d - scale * (rot @ mu_s)
    return scale, rot, trans


def _geodesic_median_so3(mats: Float64[ndarray, "t 3 3"], n_iters: int = 12) -> Float64[ndarray, "3 3"]:
    """Weiszfeld geodesic median on ``SO(3)`` for a stack of rotation matrices."""
    mean_m: Float64[ndarray, "3 3"] = mats.mean(axis=0)
    u: Float64[ndarray, "3 3"]
    vt: Float64[ndarray, "3 3"]
    u, _, vt = np.linalg.svd(mean_m)
    rot: Float64[ndarray, "3 3"] = u @ vt
    if float(np.linalg.det(rot)) < 0.0:
        u[:, -1] *= -1.0
        rot = u @ vt
    for _ in range(n_iters):
        log_vecs: Float64[ndarray, "t 3"] = np.stack(
            [Rotation.from_matrix(rot.T @ mats[t_i]).as_rotvec() for t_i in range(len(mats))]
        )
        norms: Float64[ndarray, "t"] = np.linalg.norm(log_vecs, axis=1)
        weights: Float64[ndarray, "t"] = 1.0 / np.maximum(norms, 1e-4)
        step: Float64[ndarray, "3"] = np.sum(log_vecs * weights[:, None], axis=0) / float(np.sum(weights))
        rot = rot @ Rotation.from_rotvec(step).as_matrix()
        if float(np.linalg.norm(step)) < 1e-6:
            break
    return rot


def _rescale_trunk_intrinsics_square(
    intrinsics: Float64[ndarray, "c 3 3"],
    *,
    grid_hw: tuple[int, int],
    image_size_wh: Int64[ndarray, "c 2"],
) -> Float64[ndarray, "c 3 3"]:
    """Rescale trunk-grid intrinsics to full image pixels and enforce square pixels (``fx == fy``).

    Any predicted ``fx != fy`` after rescaling from the patch-16 trunk grid comes from anisotropic
    grid rounding rather than camera optics (matching upstream ``dmap``'s ``square_pixels``).
    """
    grid_h, grid_w = grid_hw
    ks_full: Float64[ndarray, "c 3 3"] = intrinsics.copy()
    sx: Float64[ndarray, "c"] = image_size_wh[:, 0].astype(np.float64) / float(grid_w)
    sy: Float64[ndarray, "c"] = image_size_wh[:, 1].astype(np.float64) / float(grid_h)
    ks_full[:, 0, :] *= sx[:, None]
    ks_full[:, 1, :] *= sy[:, None]
    f_sq: Float64[ndarray, "c"] = np.sqrt(ks_full[:, 0, 0] * ks_full[:, 1, 1])
    ks_full[:, 0, 0] = f_sq
    ks_full[:, 1, 1] = f_sq
    return ks_full


def robust_average_rig(
    world_T_cam_ts: Float64[ndarray, "t c 4 4"],
    intrinsics_ts: Float64[ndarray, "t c 3 3"],
) -> tuple[Float64[ndarray, "c 4 4"], Float64[ndarray, "c 3 3"]]:
    """Robustly average synchronized multi-timestamp rig estimates after Sim(3) alignment.

    Rejects degenerate timestamps with collapsed or non-finite camera centres, aligns every
    valid timestamp to the medoid timestamp via Umeyama Sim(3) (augmented by camera
    orientations for 2-camera/collinear rigs), re-aligns once to the median centres, then
    aggregates per-camera centres (median), orientations (Weiszfeld geodesic median on
    ``SO(3)``), and intrinsics (median).
    """
    n_ts_raw: int = world_T_cam_ts.shape[0]
    n_cams: int = world_T_cam_ts.shape[1]
    if n_ts_raw < 1 or n_cams < 2:
        raise ValueError("robust_average_rig requires at least 1 timestamp and 2 cameras")

    valid_ts: list[int] = []
    for t_i in range(n_ts_raw):
        poses_t = world_T_cam_ts[t_i]
        ks_t = intrinsics_ts[t_i]
        if not (np.isfinite(poses_t).all() and np.isfinite(ks_t).all()):
            continue
        c_t: Float64[ndarray, "c 3"] = poses_t[:, :3, 3]
        spread: float = float(np.median(np.linalg.norm(c_t - c_t.mean(axis=0), axis=1)))
        if spread > 1e-5:
            valid_ts.append(t_i)
    if not valid_ts:
        raise ValueError("all timestamps have degenerate or non-finite camera centres")

    poses_valid: Float64[ndarray, "tv c 4 4"] = world_T_cam_ts[valid_ts]
    ks_valid: Float64[ndarray, "tv c 3 3"] = intrinsics_ts[valid_ts]
    n_ts: int = len(valid_ts)
    if n_ts == 1:
        return poses_valid[0].copy(), ks_valid[0].copy()

    ref_idx: int = 0
    if n_ts >= 3:
        best_cost: float = float("inf")
        for i in range(n_ts):
            ci: Float64[ndarray, "c 3"] = poses_valid[i, :, :3, 3]
            ri: Float64[ndarray, "c 3 3"] = poses_valid[i, :, :3, :3]
            scale_norm: float = float(np.median(np.linalg.norm(ci - ci.mean(axis=0), axis=1)))
            costs: list[float] = []
            for j in range(n_ts):
                if i == j:
                    continue
                cj: Float64[ndarray, "c 3"] = poses_valid[j, :, :3, 3]
                rj: Float64[ndarray, "c 3 3"] = poses_valid[j, :, :3, :3]
                s_ij, r_ij, t_ij = _umeyama_sim3(cj, ci, src_rots=rj, dst_rots=ri)
                aligned_j: Float64[ndarray, "c 3"] = s_ij * (cj @ r_ij.T) + t_ij
                costs.append(float(np.median(np.linalg.norm(aligned_j - ci, axis=1))) / scale_norm)
            med_cost: float = float(np.median(costs))
            if med_cost < best_cost:
                best_cost = med_cost
                ref_idx = i

    ref_centers: Float64[ndarray, "c 3"] = poses_valid[ref_idx, :, :3, 3].copy()
    ref_rots: Float64[ndarray, "c 3 3"] = poses_valid[ref_idx, :, :3, :3].copy()
    aligned: Float64[ndarray, "tv c 4 4"] = np.tile(np.eye(4, dtype=np.float64), (n_ts, n_cams, 1, 1))
    for _ in range(2):
        for t_i in range(n_ts):
            s_t, r_t, tr_t = _umeyama_sim3(
                poses_valid[t_i, :, :3, 3],
                ref_centers,
                src_rots=poses_valid[t_i, :, :3, :3],
                dst_rots=ref_rots,
            )
            for c_i in range(n_cams):
                aligned[t_i, c_i, :3, :3] = r_t @ poses_valid[t_i, c_i, :3, :3]
                aligned[t_i, c_i, :3, 3] = s_t * (r_t @ poses_valid[t_i, c_i, :3, 3]) + tr_t
        ref_centers = np.median(aligned[:, :, :3, 3], axis=0)
        ref_rots = np.stack([_geodesic_median_so3(aligned[:, c_i, :3, :3]) for c_i in range(n_cams)])

    avg_poses: Float64[ndarray, "c 4 4"] = np.tile(np.eye(4, dtype=np.float64), (n_cams, 1, 1))
    avg_intrinsics: Float64[ndarray, "c 3 3"] = np.median(ks_valid, axis=0)
    for c_i in range(n_cams):
        avg_poses[c_i, :3, :3] = ref_rots[c_i]
        avg_poses[c_i, :3, 3] = ref_centers[c_i]
    return avg_poses, avg_intrinsics


def solve_shared_rig_ba(
    timestamp_inputs: Sequence[DenseInputs],
    camera_indices_per_timestamp: Sequence[Int64[ndarray, "_"]],
    *,
    init_world_T_cam: Float64[ndarray, "c 4 4"],
    init_intrinsics: Float64[ndarray, "c 3 3"],
    image_size_wh: Int64[ndarray, "c 2"],
    focal: RigCalibFocal = "held",
    device: str = "cuda",
    max_iterations: int = 30,
) -> RigCalibrationResult:
    """Solve ONE shared static multi-camera rig jointly across synchronized timestamps via ``dsolve``.

    Each timestamp contributes strictly intra-timestamp dense correspondences and its own
    per-view ``log_scale`` variable (absorbing LoopMap's per-call scale drift), while all
    timestamps share one set of ``C`` camera poses and intrinsics.
    """
    if not timestamp_inputs or len(timestamp_inputs) != len(camera_indices_per_timestamp):
        raise ValueError("solve_shared_rig_ba requires matching non-empty timestamp_inputs and camera indices")

    num_cams: int = init_world_T_cam.shape[0]
    if init_intrinsics.shape != (num_cams, 3, 3) or image_size_wh.shape != (num_cams, 2):
        raise ValueError("init_world_T_cam, init_intrinsics, and image_size_wh must agree on camera count")

    all_edges: list[Int64[ndarray, "e 2"]] = []
    all_host: list[Int64[ndarray, "l"]] = []
    all_px: list[Float64[ndarray, "l 2"]] = []
    all_d0: list[Float64[ndarray, "l"]] = []
    all_dff: list[Float64[ndarray, "l"]] = []
    all_dconf: list[Float64[ndarray, "l"]] = []
    all_uv: list[Float64[ndarray, "o 2"]] = []
    all_cert: list[Float32[ndarray, "o"]] = []
    pose_of_view_parts: list[Int64[ndarray, "v"]] = []
    refined_mask: Bool[ndarray, "c"] = np.zeros(num_cams, dtype=bool)
    view_offset: int = 0

    for d_t, cam_ids in zip(timestamp_inputs, camera_indices_per_timestamp, strict=True):
        n_views_t: int = d_t.n_views
        if len(cam_ids) != n_views_t:
            raise ValueError(f"camera_indices length {len(cam_ids)} != DenseInputs views {n_views_t}")
        if len(d_t.edges) == 0 or len(d_t.host_of_pixel) == 0:
            continue
        pose_of_view_parts.append(np.asarray(cam_ids, dtype=np.int64))
        all_edges.append(np.asarray(d_t.edges, dtype=np.int64) + view_offset)
        all_host.append(np.asarray(d_t.host_of_pixel, dtype=np.int64) + view_offset)
        all_px.append(d_t.pixel_xy.detach().cpu().numpy() if torch.is_tensor(d_t.pixel_xy) else np.asarray(d_t.pixel_xy, dtype=np.float64))
        all_d0.append(d_t.depth0.detach().cpu().numpy() if torch.is_tensor(d_t.depth0) else np.asarray(d_t.depth0, dtype=np.float64))
        all_dff.append(d_t.depth_ff.detach().cpu().numpy() if torch.is_tensor(d_t.depth_ff) else np.asarray(d_t.depth_ff, dtype=np.float64))
        all_dconf.append(d_t.depth_conf.detach().cpu().numpy() if torch.is_tensor(d_t.depth_conf) else np.asarray(d_t.depth_conf, dtype=np.float64))
        all_uv.append(d_t.match_uv.detach().cpu().numpy() if torch.is_tensor(d_t.match_uv) else np.asarray(d_t.match_uv, dtype=np.float64))
        all_cert.append(d_t.certainty.detach().cpu().numpy() if torch.is_tensor(d_t.certainty) else np.asarray(d_t.certainty, dtype=np.float32))
        view_offset += n_views_t

    if not all_edges:
        raise ValueError("no valid intra-timestamp correspondences across the supplied timestamps")

    pose_of_view: Int64[ndarray, "v_total"] = np.concatenate(pose_of_view_parts)
    total_views: int = len(pose_of_view)
    edges: Int64[ndarray, "e_total 2"] = np.concatenate(all_edges, axis=0)
    host_of_pixel: Int64[ndarray, "l_total"] = np.concatenate(all_host, axis=0)
    pixel_xy: Float64[ndarray, "l_total 2"] = np.concatenate(all_px, axis=0)
    depth0: Float64[ndarray, "l_total"] = np.concatenate(all_d0, axis=0)
    depth_ff: Float64[ndarray, "l_total"] = np.concatenate(all_dff, axis=0)
    depth_conf: Float64[ndarray, "l_total"] = np.concatenate(all_dconf, axis=0)
    match_uv: Float64[ndarray, "o_total 2"] = np.concatenate(all_uv, axis=0)
    certainty: Float32[ndarray, "o_total"] = np.concatenate(all_cert, axis=0)

    # Mark only cameras that participate in cross-camera correspondence edges and verify one connected rig component.
    cam_edges: Int64[ndarray, "e_total 2"] = pose_of_view[edges]
    adj: dict[int, set[int]] = {}
    for src_c, tgt_c in cam_edges.tolist():
        if src_c == tgt_c:
            continue
        adj.setdefault(src_c, set()).add(tgt_c)
        adj.setdefault(tgt_c, set()).add(src_c)
    if len(adj) < 2:
        raise ValueError("shared-rig BA requires at least two cameras linked by cross-camera correspondences")
    start_node: int = min(adj)
    visited: set[int] = {start_node}
    stack: list[int] = [start_node]
    while stack:
        cur = stack.pop()
        for nxt in adj[cur]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append(nxt)
    if len(visited) != len(adj):
        disconnected: list[int] = sorted(set(adj) - visited)
        raise ValueError(
            f"shared-rig correspondence graph is disconnected: component {sorted(visited)} "
            f"has no cross-camera link to {disconnected}"
        )
    for cam_id in visited:
        refined_mask[cam_id] = True

    if focal == "shared":
        if not np.all(image_size_wh == image_size_wh[0]):
            raise ValueError("focal='shared' requires all cameras to share identical image dimensions; use focal='held' or 'per-photo'")
        if not np.allclose(init_intrinsics[:, :2, 2], init_intrinsics[0, :2, 2], atol=1.0):
            raise ValueError("focal='shared' requires compatible principal points across cameras (within 1 px); use focal='held' or 'per-photo'")
        shared_f: float = float(np.median(init_intrinsics[:, 0, 0]))
        shared_cx: float = float(init_intrinsics[0, 0, 2])
        shared_cy: float = float(init_intrinsics[0, 1, 2])
        cam_params: Float64[ndarray, "1 4"] = np.array([[shared_f, shared_f, shared_cx, shared_cy]], dtype=np.float64)
        cam_sizes: Float64[ndarray, "1 2"] = image_size_wh[:1].astype(np.float64)
        cam_of_view: Int64[ndarray, "v_total"] = np.zeros(total_views, dtype=np.int64)
    else:
        cam_params = np.column_stack(
            [init_intrinsics[:, 0, 0], init_intrinsics[:, 1, 1], init_intrinsics[:, 0, 2], init_intrinsics[:, 1, 2]]
        ).astype(np.float64)
        cam_sizes = image_size_wh.astype(np.float64)
        cam_of_view = pose_of_view.copy()

    pb = dsolve.Problem("shared_rig_ba")
    pose_var = pb.variables(
        "pose",
        SE3("world_from_cam"),
        init=se3_rows_from_matrix(init_world_T_cam),
        constant=~refined_mask,
    )
    cam_const: Bool[ndarray, "_"] | None
    if focal == "shared":
        cam_const = None
    elif focal == "held":
        cam_const = np.ones(num_cams, dtype=bool)
    else:
        cam_const = ~refined_mask
    cam_var = pb.variables(
        "camera",
        DsolveCamera("PINHOLE", free=("f",)),
        init=CameraRows(cam_params, cam_sizes),
        constant=cam_const,
    )
    scale_var = pb.variables("log_scale", LogScale(), init=np.zeros(total_views, dtype=np.float64))
    depth_var = pb.landmarks(
        "depth",
        AnchoredDepth(InvDepth()),
        init=1.0 / np.maximum(depth0, 1e-4),
        host=host_of_pixel,
        pixel=pixel_xy,
        bounds=dsolve.lower(1e-6),
        ordered=True,
    )
    obs = Star(depth_var, edges=edges)
    pb.add(
        "reproj",
        dense.Options.reprojection,
        obs,
        refs={
            "host": pose_var[obs.host.map(pose_of_view)],
            "target": pose_var[obs.target.map(pose_of_view)],
            "host_camera": cam_var[obs.host.map(cam_of_view)],
            "target_camera": cam_var[obs.target.map(cam_of_view)],
        },
        data={"uv": match_uv},
        weight=(certainty, 1.0 / obs.views_per_host),
        loss=CauchyLoss(a=Pixels(2.0), invalid="ceiling"),
    )
    depth_prior = dense.Options.depth_prior
    assert depth_prior is not None
    one = obs.hosts_only()
    pb.add(
        "depth_prior",
        log_depth_prior(),
        one,
        refs={"scale": scale_var[one.host]},
        data={"target": depth_ff},
        weight=depth_prior.weight * depth_conf,
        loss=depth_prior.loss,
    )
    pb.solver = dense.trust_region(
        max_trust_region_radius=1e16,
        max_num_iterations=max_iterations,
        landmark_damping=1e-4,
    )
    pb.gauge = Gauge("first_frame_scale", "pose")
    assert pb.gauge is not None

    compiled = dsolve.compile(pb, device=device)  # pyrefly: ignore  # not-callable — dsolve re-exports compile() from _solve
    with compiled.prepare(pb) as prepared:
        solution = prepared.solve()

    solved_rows: Float64[ndarray, "c 12"] = solution["pose"].detach().double().cpu().numpy().reshape(num_cams, 12)
    solved_world_T_cam: Float64[ndarray, "c 4 4"] = _from_rows(solved_rows)
    solved_cam_params: Float64[ndarray, "k 4"] = solution["camera"].detach().double().cpu().numpy().reshape(-1, 4)
    solved_intrinsics: Float64[ndarray, "c 3 3"] = np.tile(np.eye(3, dtype=np.float64), (num_cams, 1, 1))
    if focal == "shared":
        f_val: float = float(solved_cam_params[0, 0])
        solved_intrinsics[:, 0, 0] = f_val
        solved_intrinsics[:, 1, 1] = f_val
        solved_intrinsics[:, 0, 2] = float(solved_cam_params[0, 2])
        solved_intrinsics[:, 1, 2] = float(solved_cam_params[0, 3])
    else:
        solved_intrinsics[:, 0, 0] = solved_cam_params[:, 0]
        solved_intrinsics[:, 1, 1] = solved_cam_params[:, 1]
        solved_intrinsics[:, 0, 2] = solved_cam_params[:, 2]
        solved_intrinsics[:, 1, 2] = solved_cam_params[:, 3]

    return RigCalibrationResult(
        world_T_cam=solved_world_T_cam,
        intrinsics=solved_intrinsics,
        image_size_wh=image_size_wh.astype(np.int64),
        refined=refined_mask,
        num_timestamps=len(all_edges),
        initial_cost=float(solution.summary.iterations[0].cost),
        final_cost=float(solution.summary.final_cost),
    )


def _from_rows(rows: Float64[ndarray, "n 12"]) -> Float64[ndarray, "n 4 4"]:
    world_T_cam: Float64[ndarray, "n 4 4"] = np.tile(np.eye(4), (len(rows), 1, 1))
    world_T_cam[:, :3] = matrix_from_se3_rows(rows)
    return world_T_cam


MIN_PARALLAX: float = 0.01
"""Least distance between the outermost cameras, in median depths. Photos from one spot give LoopMap cameras at most 0.001 apart;
the closest of 47 evaluation sets were 0.23 apart. Without parallax nothing ties DMap's depth scale of one photo to the next."""


def combine(start: SceneGeometry, cameras: RefinedCameras) -> SceneGeometry:
    """Put the refined cameras and LoopMap's depth, at the refined scale, into one scene with every photo.

    Photos taken from one spot keep LoopMap's own result.
    """
    centres: Float64[ndarray, "k 3"] = start.world_T_cam[cameras.views, :3, 3]
    spread: float = float(np.linalg.norm(centres[:, None] - centres[None], axis=-1).max())
    if spread < MIN_PARALLAX * float(np.median(start.depth[cameras.views])):
        return replace(start, loopmap_only="the photos are all taken from one spot, so DMap has no parallax")
    kept: Bool[ndarray, "n"] = np.zeros(len(start.world_T_cam), dtype=bool)
    kept[cameras.views] = True
    start_rows: Float64[ndarray, "n 12"] = se3_rows_from_matrix(start.world_T_cam)
    refined_rows: Float64[ndarray, "n 12"] = start_rows.copy()
    refined_rows[cameras.views] = se3_rows_from_matrix(cameras.world_T_cam)
    aligned: tuple[Float64[ndarray, "n 12"], float] = aligned_start(start_rows, refined_rows, kept)

    world_T_cam: Float64[ndarray, "n 4 4"] = _from_rows(aligned[0])
    world_T_cam[cameras.views] = cameras.world_T_cam
    intrinsics: Float64[ndarray, "n 3 3"] = start.intrinsics.copy()
    intrinsics[cameras.views] = cameras.intrinsics
    depth: Float32[ndarray, "n h w"] = start.depth * np.float32(aligned[1])
    for view, solved in zip(cameras.views, cameras.depth, strict=True):
        coarse: Float32[ndarray, "grid_h grid_w"] = cv2.resize(start.depth[view], solved.shape[::-1], interpolation=cv2.INTER_NEAREST)
        both: Bool[ndarray, "grid_h grid_w"] = (solved > 0) & (coarse > 0)
        if both.any():
            depth[view] = start.depth[view] * np.median(solved[both] / coarse[both])
    return SceneGeometry(world_T_cam=world_T_cam, intrinsics=intrinsics, depth=depth, refined=kept)


class LoopMapWithStart(LoopMap):
    """DMap's LoopMap trunk that also keeps its cameras and depth: DMap itself drops those of the photos it leaves out."""

    start: SceneGeometry | None = None
    """LoopMap's result for the photos of the current call."""

    def run(self, images: Tensor, *, geometry_device: str | None = None) -> tuple[TrunkTokens, InitGeometry]:
        """Run DMap's trunk and keep a copy of its geometry off the GPU, where the solver needs the memory."""
        output: tuple[TrunkTokens, InitGeometry] = super().run(images, geometry_device=geometry_device)
        geometry: InitGeometry = output[1]
        self.start = SceneGeometry(
            world_T_cam=geometry.world_from_cam.double().numpy(force=True),
            intrinsics=geometry.K.double().numpy(force=True),
            depth=geometry.depth.float().numpy(force=True),
            refined=np.zeros(len(geometry.depth), dtype=bool),
        )
        return output


def _roma_refiner(local_files_only: bool) -> Path:
    """The convolutional refiner's checkpoint, in torch hub's cache like the other checkpoints without a Hugging Face repo."""
    weights: Weights = REGISTRY["romaomega"]
    assert weights.url is not None
    path: Path = Path(torch.hub.get_dir()) / "checkpoints" / weights.filename
    if not path.is_file():
        if local_files_only:
            raise FileNotFoundError(f"{path} is missing: download it from {weights.url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=weights.sha256)
    return path


@dataclass(frozen=True, slots=True)
class CheckpointFiles:
    """The three checkpoints of the backend."""

    trunk: Path
    """LoopMap."""
    matcher: Path
    """DMap's matcher for LoopMap's features."""
    refiner: Path
    """RoMa's convolutional refiner."""


def checkpoint_files(*, local_files_only: bool) -> CheckpointFiles:
    """Find the checkpoints, downloaded into the shared caches when they are missing.

    DMap's registry names its own two. LoopMap's is the revision that the ``loopmap`` backend loads, so it is cached once.
    """
    matcher: Weights = REGISTRY["dmap_loopmap"]
    assert matcher.hf is not None
    trunk: str = hf_hub_download(LOOPMAP_REPO_ID, "model.safetensors", revision=LOOPMAP_CHECKPOINT_REVISION, local_files_only=local_files_only)
    return CheckpointFiles(
        trunk=Path(trunk),
        matcher=Path(hf_hub_download(matcher.hf[0], matcher.filename, revision=matcher.hf[1], local_files_only=local_files_only)),
        refiner=_roma_refiner(local_files_only),
    )


class DMapRefiner:
    """LoopMap, DMap's matcher and its solver, resident on the GPU after the first call."""

    def __init__(self, *, local_files_only: bool) -> None:
        files: CheckpointFiles = checkpoint_files(local_files_only=local_files_only)
        # DMap knows a checkpoint by its file name, and `model.safetensors` is another model's there.
        self._links = tempfile.TemporaryDirectory(prefix="dmap-weights-")
        trunk: Path = Path(self._links.name) / REGISTRY["loopmap"].filename
        trunk.symlink_to(files.trunk.resolve())
        self._files: CheckpointFiles = replace(files, trunk=trunk)
        # Loaded in the first call, not here: DMap picks the memory settings from the photos and the free GPU memory.
        self._models: dict[object, torch.nn.Module] = {}
        # DMap asks for this before any Triton kernel of the process is built, so that its kernel cache is found again.
        prepare_lowering(cuda_arch(torch.device("cuda")))

    def __call__(self, rgb_list: list[UInt8[ndarray, "_ _ 3"]], *, focal: DMapFocal) -> SceneGeometry:
        """Reconstruct the photos; when DMap links no two of them, this is LoopMap's own result and no camera is refined."""
        with unified_memory_mem_get_info("cuda"), tempfile.TemporaryDirectory(prefix="dmap-photos-") as folder:
            photos_dir: Path = Path(folder) / "photos"
            photos_dir.mkdir()
            names: list[str] = [f"{index:06d}.bmp" for index in range(len(rgb_list))]
            for name, rgb in zip(names, rgb_list, strict=True):
                Image.fromarray(rgb).save(photos_dir / name)
            scene = resolve_scene(dmap_config(focal), photo_headers(photos_dir))
            canvas_wh: tuple[int, int] = scene.photos.frame.details()["canvas_wh"]
            # DMap plans the memory as if it had yet to load the models, so those already on the GPU count as free.
            held_bytes: int = sum(tensor.nbytes for model in self._models.values() for tensor in (*model.parameters(), *model.buffers()))
            try:
                pipeline: PipelinePreset = fit_photos(
                    scene.pipeline, LoopMapWithStart, [(len(names), canvas_wh)], None, "cuda", held_bytes=held_bytes
                )
            except ValueError as error:
                raise UnsupportedPhotosError(str(error)) from error
            front_end: FrontEnd = load_front_end(
                pipeline,
                trunk_weights=self._files.trunk,
                matcher_weights=self._files.matcher,
                refiner_weights=self._files.refiner,
                refiner_compile="fused",
                trunk=f"{__name__}:{LoopMapWithStart.__name__}",
                held=self._models,
            )
            trunk = front_end.trunk
            assert isinstance(trunk, LoopMapWithStart)
            try:
                inputs, _, _ = matched_inputs(front_end, pipeline, photos_dir, scene.photos, Path(folder), scene.known)
                result, _, kept, _ = register(inputs, pipeline.ba, scene.photos.sizes, print)
            except ValueError as error:
                if not str(error).startswith("No overlap"):
                    raise
                assert trunk.start is not None
                return replace(trunk.start, loopmap_only="no two photos overlap enough to match them")
            else:
                assert trunk.start is not None
                start: SceneGeometry = trunk.start
            finally:
                trunk.start = None

        grid_h, grid_w = start.depth.shape[1:]
        params: Float64[ndarray, "m 4"] = camera_rows(inputs, result).params[inputs.camera_of_view]
        intrinsics: Float64[ndarray, "m 3 3"] = np.tile(np.eye(3), (len(params), 1, 1))
        intrinsics[:, (0, 1, 0, 1), (0, 1, 2, 2)] = params * np.tile((grid_w, grid_h) / inputs.image_size(), 2)
        solved: Float32[Tensor, "pixels"] = 1 / result.solution["depth"].flatten().float()
        depth: Float32[ndarray, "m match_h match_w"] = np.zeros((inputs.n_views, *inputs.grid_hw), dtype=np.float32)
        depth[inputs.host_of_pixel, *inputs.pixel_rc.T] = torch.where(torch.isfinite(solved) & (solved > 0), solved, 0.0).numpy(force=True)
        cameras: RefinedCameras = RefinedCameras(
            views=np.array([names.index(name) for name in inputs.names], dtype=np.int64)[kept],
            world_T_cam=_from_rows(pose_rows(inputs, result)[1][kept]),
            intrinsics=intrinsics[kept],
            depth=depth[kept],
        )
        return combine(start, cameras)

    def calibrate_rig(
        self,
        framesets: Sequence[list[UInt8[ndarray, "_ _ 3"]]],
        *,
        focal: RigCalibFocal = "held",
        memory: Literal["auto", "default", "lean", "offload"] = "lean",
        max_iterations: int = 30,
    ) -> RigCalibrationResult:
        """Calibrate ONE shared static rig jointly over ``framesets`` (10-20 synchronized timestamps).

        Initializes poses and intrinsics from the Sim(3)-aligned robust multi-timestamp average of
        LoopMap's predictions, then refines the shared rig via ``solve_shared_rig_ba``. Defaults
        to ``focal="held"`` so LoopMap's multi-frame median focals break the focal-vs-depth gauge
        drift on sparse inward-looking fixed rigs.
        """
        if not framesets:
            raise ValueError("calibrate_rig requires at least one synchronized frameset")
        num_cams: int = len(framesets[0])
        if num_cams < 2:
            raise UnsupportedPhotosError("DMap needs at least two cameras per timestamp")
        if any(len(fs) != num_cams for fs in framesets):
            raise ValueError("every frameset in calibrate_rig must contain the same number of cameras")

        image_size_wh: Int64[ndarray, "c 2"] = np.array(
            [[rgb.shape[1], rgb.shape[0]] for rgb in framesets[0]], dtype=np.int64
        )
        names: list[str] = [f"{index:06d}.bmp" for index in range(num_cams)]
        cfg_focal: DMapFocal = "shared" if focal == "shared" else "per-photo"
        ts_inputs: list[DenseInputs] = []
        ts_cam_indices: list[Int64[ndarray, "_"]] = []
        lm_poses_all: list[Float64[ndarray, "c 4 4"]] = []
        lm_ks_all: list[Float64[ndarray, "c 3 3"]] = []
        matched_lm_poses: list[Float64[ndarray, "c 4 4"]] = []

        for rgb_list in framesets:
            with unified_memory_mem_get_info("cuda"), tempfile.TemporaryDirectory(prefix="dmap-calib-") as folder:
                photos_dir: Path = Path(folder) / "photos"
                photos_dir.mkdir()
                for name, rgb in zip(names, rgb_list, strict=True):
                    Image.fromarray(rgb).save(photos_dir / name)
                scene = resolve_scene(dmap_config(cfg_focal, memory=memory), photo_headers(photos_dir))
                canvas_wh: tuple[int, int] = scene.photos.frame.details()["canvas_wh"]
                held_bytes: int = sum(
                    tensor.nbytes for model in self._models.values() for tensor in (*model.parameters(), *model.buffers())
                )
                pipeline: PipelinePreset = fit_photos(
                    scene.pipeline, LoopMapWithStart, [(num_cams, canvas_wh)], None, "cuda", held_bytes=held_bytes
                )
                front_end: FrontEnd = load_front_end(
                    pipeline,
                    trunk_weights=self._files.trunk,
                    matcher_weights=self._files.matcher,
                    refiner_weights=self._files.refiner,
                    refiner_compile="fused",
                    trunk=f"{__name__}:{LoopMapWithStart.__name__}",
                    held=self._models,
                )
                trunk = front_end.trunk
                assert isinstance(trunk, LoopMapWithStart)
                start_t: SceneGeometry | None = None
                inputs: DenseInputs | None = None
                try:
                    inputs, _, _ = matched_inputs(front_end, pipeline, photos_dir, scene.photos, Path(folder), scene.known)
                    start_t = trunk.start
                except ValueError as error:
                    start_t = trunk.start
                    if not str(error).startswith("No overlap"):
                        raise
                finally:
                    trunk.start = None

                if inputs is None or start_t is None:
                    del front_end, trunk
                    continue

                grid_h, grid_w = start_t.depth.shape[1:]
                ks_full: Float64[ndarray, "c 3 3"] = _rescale_trunk_intrinsics_square(
                    start_t.intrinsics,
                    grid_hw=(grid_h, grid_w),
                    image_size_wh=image_size_wh,
                )
                lm_poses_all.append(start_t.world_T_cam.copy())
                lm_ks_all.append(ks_full)

                cam_ids: Int64[ndarray, "_"] = np.array([names.index(name) for name in inputs.names], dtype=np.int64)
                # Move arrays to CPU immediately so multi-timestamp accumulation stays within 11 GB VRAM.
                cpu_inputs = replace(
                    inputs,
                    pixel_rc=inputs._stored_rc,
                    pixel_xy=inputs.pixel_xy.detach().cpu().numpy() if torch.is_tensor(inputs.pixel_xy) else inputs.pixel_xy,
                    depth0=inputs.depth0.detach().cpu().numpy() if torch.is_tensor(inputs.depth0) else inputs.depth0,
                    depth_ff=inputs.depth_ff.detach().cpu().numpy() if torch.is_tensor(inputs.depth_ff) else inputs.depth_ff,
                    depth_conf=inputs.depth_conf.detach().cpu().numpy() if torch.is_tensor(inputs.depth_conf) else inputs.depth_conf,
                    match_uv=inputs.match_uv.detach().cpu().numpy() if torch.is_tensor(inputs.match_uv) else inputs.match_uv,
                    certainty=inputs.certainty.detach().cpu().numpy() if torch.is_tensor(inputs.certainty) else inputs.certainty,
                )
                ts_inputs.append(cpu_inputs)
                ts_cam_indices.append(cam_ids)
                matched_lm_poses.append(start_t.world_T_cam.copy())
                del inputs, front_end, trunk
                torch.cuda.empty_cache()

        if not lm_poses_all or not ts_inputs:
            raise UnsupportedPhotosError("no timestamp had enough overlap to calibrate the rig")

        init_poses, init_intrinsics = robust_average_rig(np.stack(lm_poses_all), np.stack(lm_ks_all))

        # Unload front-end models before the pooled shared-rig BA to keep peak VRAM minimal.
        self.unload()
        torch.cuda.empty_cache()

        # Align every timestamp's initial depth0 and depth_ff into init_poses's world scale.
        scaled_inputs: list[DenseInputs] = []
        valid_cam_indices: list[Int64[ndarray, "_"]] = []
        for d_t, cam_ids, lm_p in zip(ts_inputs, ts_cam_indices, matched_lm_poses, strict=True):
            if len(cam_ids) < 2:
                continue
            try:
                scale_t, _, _ = _umeyama_sim3(
                    lm_p[cam_ids, :3, 3],
                    init_poses[cam_ids, :3, 3],
                    src_rots=lm_p[cam_ids, :3, :3],
                    dst_rots=init_poses[cam_ids, :3, :3],
                )
            except ValueError:
                continue
            if scale_t != 1.0:
                d_t = replace(
                    d_t,
                    pixel_rc=d_t._stored_rc,
                    depth0=np.asarray(d_t.depth0, dtype=np.float64) * scale_t,
                    depth_ff=np.asarray(d_t.depth_ff, dtype=np.float64) * scale_t,
                )
            scaled_inputs.append(d_t)
            valid_cam_indices.append(cam_ids)

        if not scaled_inputs:
            raise UnsupportedPhotosError("no timestamp had valid non-degenerate camera baselines for shared-rig BA")

        with unified_memory_mem_get_info("cuda"):
            return solve_shared_rig_ba(
                scaled_inputs,
                valid_cam_indices,
                init_world_T_cam=init_poses,
                init_intrinsics=init_intrinsics,
                image_size_wh=image_size_wh,
                focal=focal,
                device="cuda",
                max_iterations=max_iterations,
            )

    def to(self, device: str) -> None:
        """Move the loaded models; before the first call there are none."""
        for model in self._models.values():
            model.to(device)

    def unload(self) -> None:
        """Free the GPU memory; the next call loads the models again."""
        self._models.clear()
        gc.collect()  # DMap's models hold references to themselves

    def close(self) -> None:
        """Drop the models and the folder with the checkpoint link."""
        self.unload()
        self._links.cleanup()
