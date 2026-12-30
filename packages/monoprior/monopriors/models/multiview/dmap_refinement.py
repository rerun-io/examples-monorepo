"""DMap behind LoopMap: dense matches from LoopMap's own features, then dense bundle adjustment of the cameras.

One LoopMap run gives the starting cameras, the depth and the features DMap matches on, so LoopMap is loaded once. The
result keeps LoopMap's depth, which has more pixels than DMap's and is as accurate per photo, and takes from DMap the
cameras and each photo's depth scale. DMap leaves out photos it cannot link to the others; those keep LoopMap's camera,
moved into the refined world.

Imported only by the ``dmap`` backend: ``recipes/dmap-src`` is installed in the monoprior environments alone.
"""

import gc
import tempfile
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal
from unittest.mock import patch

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
from dmap.pipeline.resolution import Resolved, resolve_scene
from dmap.pipeline.scene import FrontEnd, fit_photos, load_front_end
from dmap.pipeline.solve import pose_rows
from dsolve import Camera as DsolveCamera
from dsolve import Gauge, dense
from dsolve.compiler.kernel.backend import cuda_arch, prepare_lowering
from dsolve.factors import CauchyLoss, Pixels, log_depth_prior
from dsolve.geometry import SE3, AnchoredDepth, InvDepth, LogScale, matrix_from_se3_rows, se3_rows_from_matrix
from dsolve.problem import CameraRows, Star
from huggingface_hub import hf_hub_download
from jaxtyping import Bool, Float32, Float64, Int32, Int64, UInt8
from numpy import ndarray
from PIL import Image
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial.transform import Rotation
from torch import Tensor

from monopriors.models.multiview.multiview_predictor import LOOPMAP_CHECKPOINT_REVISION, LOOPMAP_REPO_ID, DMapFocal, UnsupportedPhotosError

RigCalibFocal = Literal["held", "shared", "per-photo"]


def dmap_config(focal: DMapFocal, compute: Compute | None = None) -> Config:
    """DMap's defaults, except that our cameras are pinholes and a free principal point drifts when there are few photos."""
    return Config(
        camera=Camera(model="PINHOLE", principal_point="held", turn="off", sharing="per-image" if focal == "per-photo" else "auto"),
        compute=compute or Compute(),
    )


@contextmanager
def unified_memory_mem_get_info() -> Generator[None]:
    """Where the GPU shares the machine's memory (DGX Spark), let torch report what a process can really get.

    There ``torch.cuda.mem_get_info`` returns Linux ``MemFree``, without the page cache that the kernel gives back on
    demand, and DMap and dsolve refuse small scenes. This reports ``MemAvailable`` instead, or less under a cgroup limit.
    """
    if not (torch.cuda.is_available() and torch.cuda.get_device_properties("cuda").is_integrated):
        yield
        return
    from dsolve.compiler.host_memory import host_available

    total: int = torch.cuda.mem_get_info()[1]
    with patch.object(torch.cuda, "mem_get_info", lambda device=None: (min(int(host_available()), total), total)):
        yield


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


def _host(values: Tensor | ndarray) -> ndarray:
    return values.numpy(force=True) if isinstance(values, Tensor) else values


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
    timestamps share one set of ``C`` camera poses and intrinsics. A camera without a link to
    another one keeps its start and has ``refined=False``.
    """
    if not timestamp_inputs or len(timestamp_inputs) != len(camera_indices_per_timestamp):
        raise ValueError("solve_shared_rig_ba requires matching non-empty timestamp_inputs and camera indices")

    num_cams: int = init_world_T_cam.shape[0]
    if init_intrinsics.shape != (num_cams, 3, 3) or image_size_wh.shape != (num_cams, 2):
        raise ValueError("init_world_T_cam, init_intrinsics, and image_size_wh must agree on camera count")

    parts: list[tuple[DenseInputs, Int64[ndarray, "_"]]] = []
    for inputs, camera_ids in zip(timestamp_inputs, camera_indices_per_timestamp, strict=True):
        if len(camera_ids) != inputs.n_views:
            raise ValueError(f"camera_indices length {len(camera_ids)} != DenseInputs views {inputs.n_views}")
        if len(inputs.edges) and len(inputs.host_of_pixel):
            parts.append((inputs, camera_ids))
    if not parts:
        raise ValueError("no valid intra-timestamp correspondences across the supplied timestamps")

    def pooled(field: str, dtype: type[np.floating]) -> ndarray:
        return np.concatenate([np.asarray(_host(getattr(inputs, field)), dtype=dtype) for inputs, _ in parts])

    first_view: Int64[ndarray, "t"] = np.cumsum([0, *(inputs.n_views for inputs, _ in parts[:-1])])
    edges: Int64[ndarray, "e_total 2"] = np.concatenate([inputs.edges + first for (inputs, _), first in zip(parts, first_view, strict=True)])
    host_of_pixel: Int64[ndarray, "l_total"] = np.concatenate([inputs.host_of_pixel + first for (inputs, _), first in zip(parts, first_view, strict=True)])
    camera_of_view: Int64[ndarray, "v_total"] = np.concatenate([camera_ids for _, camera_ids in parts])
    total_views: int = len(camera_of_view)

    camera_links: Int64[ndarray, "e_total 2"] = camera_of_view[edges]
    linked: Int64[ndarray, "k"] = np.unique(camera_links[camera_links[:, 0] != camera_links[:, 1]])
    if len(linked) < 2:
        raise ValueError("shared-rig BA requires at least two cameras linked by cross-camera correspondences")
    links = coo_array((np.ones(len(camera_links)), camera_links.T), shape=(num_cams, num_cams))
    group: Int32[ndarray, "k"] = connected_components(links, directed=False)[1][linked]
    if len(np.unique(group)) > 1:
        raise ValueError(
            f"shared-rig correspondence graph is disconnected: component {linked[group == group[0]].tolist()} "
            f"has no cross-camera link to {linked[group != group[0]].tolist()}"
        )

    # Solve the linked cameras alone: the gauge anchors the world to the first pose it is given.
    pose_of_view: Int64[ndarray, "v_total"] = np.searchsorted(linked, camera_of_view).clip(max=len(linked) - 1)
    start_intrinsics: Float64[ndarray, "k 3 3"] = init_intrinsics[linked]
    start_sizes: Int64[ndarray, "k 2"] = image_size_wh[linked]
    cam_params: Float64[ndarray, "k 4"] = start_intrinsics[:, (0, 1, 0, 1), (0, 1, 2, 2)]
    if focal == "shared":
        if not np.all(start_sizes == start_sizes[0]):
            raise ValueError("focal='shared' requires all cameras to share identical image dimensions; use focal='held' or 'per-photo'")
        if not np.allclose(cam_params[:, 2:], cam_params[0, 2:], atol=1.0):
            raise ValueError("focal='shared' requires compatible principal points across cameras (within 1 px); use focal='held' or 'per-photo'")
        cam_params = cam_params[:1].copy()
        cam_params[0, :2] = np.median(start_intrinsics[:, 0, 0])
        start_sizes = start_sizes[:1]
    cam_of_view: Int64[ndarray, "v_total"] = np.zeros_like(pose_of_view) if focal == "shared" else pose_of_view

    pb = dsolve.Problem("shared_rig_ba")
    pose_var = pb.variables("pose", SE3("world_from_cam"), init=se3_rows_from_matrix(init_world_T_cam[linked]))
    cam_var = pb.variables(
        "camera",
        DsolveCamera("PINHOLE", free=("f",)),
        init=CameraRows(cam_params, start_sizes.astype(np.float64)),
        constant=np.ones(len(cam_params), dtype=bool) if focal == "held" else None,
    )
    scale_var = pb.variables("log_scale", LogScale(), init=np.zeros(total_views, dtype=np.float64))
    depth_var = pb.landmarks(
        "depth",
        AnchoredDepth(InvDepth()),
        init=1.0 / np.maximum(pooled("depth0", np.float64), 1e-4),
        host=host_of_pixel,
        pixel=pooled("pixel_xy", np.float64),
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
        data={"uv": pooled("match_uv", np.float64)},
        weight=(pooled("certainty", np.float32), 1.0 / obs.views_per_host),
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
        data={"target": pooled("depth_ff", np.float64)},
        weight=depth_prior.weight * pooled("depth_conf", np.float64),
        loss=depth_prior.loss,
    )
    pb.solver = dense.trust_region(
        max_trust_region_radius=1e16,
        max_num_iterations=max_iterations,
        landmark_damping=1e-4,
    )
    pb.gauge = Gauge("first_frame_scale", "pose")

    compiled = dsolve.compile(pb, device=device)  # pyrefly: ignore  # not-callable — dsolve re-exports compile() from _solve
    with compiled.prepare(pb) as prepared:
        solution = prepared.solve()

    world_T_cam: Float64[ndarray, "c 4 4"] = init_world_T_cam.copy()
    world_T_cam[linked] = _from_rows(solution["pose"].double().numpy(force=True).reshape(-1, 12))
    intrinsics: Float64[ndarray, "c 3 3"] = init_intrinsics.copy()
    solved_params: Float64[ndarray, "_ 4"] = solution["camera"].double().numpy(force=True).reshape(-1, 4)
    for row, camera in enumerate(range(num_cams) if focal == "shared" else linked):
        intrinsics[camera, (0, 1, 0, 1), (0, 1, 2, 2)] = solved_params[0 if focal == "shared" else row]
    return RigCalibrationResult(
        world_T_cam=world_T_cam,
        intrinsics=intrinsics,
        image_size_wh=image_size_wh.astype(np.int64),
        refined=np.isin(np.arange(num_cams), linked),
        num_timestamps=len(parts),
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


@dataclass(frozen=True, slots=True)
class LoadedScene:
    """One set of photos and the models loaded for it."""

    folder: Path
    """Holds the photos in ``photos`` and takes DMap's files; deleted after the scene."""
    names: list[str]
    """The photos' file names, in the order of the input."""
    resolved: Resolved
    """DMap's settings for these photos."""
    pipeline: PipelinePreset
    """The same with the memory settings that fit the GPU."""
    front_end: FrontEnd
    """LoopMap, the matcher and the refiner."""
    trunk: LoopMapWithStart
    """The front end's LoopMap, which holds its cameras and depth until the scene ends."""


class DMapFrontEnd:
    """LoopMap, DMap's matcher and its refiner, resident on the GPU after the first scene."""

    def __init__(self, *, local_files_only: bool) -> None:
        files: CheckpointFiles = checkpoint_files(local_files_only=local_files_only)
        # DMap knows a checkpoint by its file name, and `model.safetensors` is another model's there.
        self._links = tempfile.TemporaryDirectory(prefix="dmap-weights-")
        trunk: Path = Path(self._links.name) / REGISTRY["loopmap"].filename
        trunk.symlink_to(files.trunk.resolve())
        self._files: CheckpointFiles = replace(files, trunk=trunk)
        # Loaded for the first scene, not here: DMap picks the memory settings from the photos and the free GPU memory.
        self._models: dict[object, torch.nn.Module] = {}
        # DMap asks for this before any Triton kernel of the process is built, so that its kernel cache is found again.
        prepare_lowering(cuda_arch(torch.device("cuda")))

    @contextmanager
    def scene(self, photos: Iterable[UInt8[ndarray, "_ _ 3"]], config: Config) -> Generator[LoadedScene]:
        """Give DMap the photos as files and load the models with the settings that fit them; too many photos are refused."""
        with unified_memory_mem_get_info(), tempfile.TemporaryDirectory(prefix="dmap-scene-") as folder:
            photos_dir: Path = Path(folder) / "photos"
            photos_dir.mkdir()
            names: list[str] = []
            for index, rgb in enumerate(photos):
                names.append(f"{index:06d}.bmp")
                Image.fromarray(rgb).save(photos_dir / names[-1])
            resolved: Resolved = resolve_scene(config, photo_headers(photos_dir))
            canvas_wh: tuple[int, int] = resolved.photos.frame.details()["canvas_wh"]
            # DMap plans the memory as if it had yet to load the models, so those already on the GPU count as free.
            held_bytes: int = sum(tensor.nbytes for model in self._models.values() for tensor in (*model.parameters(), *model.buffers()))
            try:
                pipeline: PipelinePreset = fit_photos(
                    resolved.pipeline, LoopMapWithStart, [(len(names), canvas_wh)], None, "cuda", held_bytes=held_bytes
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
                yield LoadedScene(Path(folder), names, resolved, pipeline, front_end, trunk)
            finally:
                trunk.start = None

    def to(self, device: str) -> None:
        """Move the loaded models; before the first scene there are none."""
        for model in self._models.values():
            model.to(device)

    def unload(self) -> None:
        """Free the GPU memory; the next scene loads the models again."""
        self._models.clear()
        gc.collect()  # DMap's models hold references to themselves
        torch.cuda.empty_cache()

    def close(self) -> None:
        """Drop the models and the folder with the checkpoint link."""
        self.unload()
        self._links.cleanup()


@dataclass(frozen=True, slots=True)
class MatchedTimestamp:
    """What one timestamp brings to the shared rig: LoopMap's cameras and DMap's matches, off the GPU."""

    inputs: DenseInputs
    """The matches between the photos that DMap linked."""
    camera_ids: Int64[ndarray, "_"]
    """The camera of each linked photo."""
    world_T_cam: Float64[ndarray, "c 4 4"]
    """LoopMap's camera-to-world poses of all cameras."""
    intrinsics: Float64[ndarray, "c 3 3"]
    """LoopMap's pinhole intrinsics of all cameras, in image pixels."""


class DMapRefiner(DMapFrontEnd):
    """DMap's matches and its solver on LoopMap's cameras."""

    def __call__(self, rgb_list: list[UInt8[ndarray, "_ _ 3"]], *, focal: DMapFocal) -> SceneGeometry:
        """Reconstruct the photos; when DMap links no two of them, this is LoopMap's own result and no camera is refined."""
        with self.scene(rgb_list, dmap_config(focal)) as scene:
            photos = scene.resolved.photos
            try:
                inputs, _, _ = matched_inputs(scene.front_end, scene.pipeline, scene.folder / "photos", photos, scene.folder, scene.resolved.known)
                result, _, kept, _ = register(inputs, scene.pipeline.ba, photos.sizes, print)
            except ValueError as error:
                if not str(error).startswith("No overlap"):
                    raise
                assert scene.trunk.start is not None
                return replace(scene.trunk.start, loopmap_only="no two photos overlap enough to match them")
            assert scene.trunk.start is not None
            start: SceneGeometry = scene.trunk.start

        grid_h, grid_w = start.depth.shape[1:]
        params: Float64[ndarray, "m 4"] = camera_rows(inputs, result).params[inputs.camera_of_view]
        intrinsics: Float64[ndarray, "m 3 3"] = np.tile(np.eye(3), (len(params), 1, 1))
        intrinsics[:, (0, 1, 0, 1), (0, 1, 2, 2)] = params * np.tile((grid_w, grid_h) / inputs.image_size(), 2)
        solved: Float32[Tensor, "pixels"] = 1 / result.solution["depth"].flatten().float()
        depth: Float32[ndarray, "m match_h match_w"] = np.zeros((inputs.n_views, *inputs.grid_hw), dtype=np.float32)
        depth[inputs.host_of_pixel, *inputs.pixel_rc.T] = torch.where(torch.isfinite(solved) & (solved > 0), solved, 0.0).numpy(force=True)
        cameras: RefinedCameras = RefinedCameras(
            views=np.array([scene.names.index(name) for name in inputs.names], dtype=np.int64)[kept],
            world_T_cam=_from_rows(pose_rows(inputs, result)[1][kept]),
            intrinsics=intrinsics[kept],
            depth=depth[kept],
        )
        return combine(start, cameras)

    def _match_timestamp(self, rgb_list: list[UInt8[ndarray, "_ _ 3"]], config: Config) -> MatchedTimestamp | None:
        """Match the photos of one timestamp; None when no two of them overlap."""
        with self.scene(rgb_list, config) as scene:
            try:
                inputs, _, _ = matched_inputs(
                    scene.front_end, scene.pipeline, scene.folder / "photos", scene.resolved.photos, scene.folder, scene.resolved.known
                )
            except ValueError as error:
                if not str(error).startswith("No overlap"):
                    raise
                return None
            assert scene.trunk.start is not None
            start: SceneGeometry = scene.trunk.start
        fields = ("pixel_xy", "depth0", "depth_ff", "depth_conf", "match_uv", "certainty")
        return MatchedTimestamp(
            inputs=replace(inputs, pixel_rc=inputs._stored_rc, **{field: _host(getattr(inputs, field)) for field in fields}),
            camera_ids=np.array([scene.names.index(name) for name in inputs.names], dtype=np.int64),
            world_T_cam=start.world_T_cam,
            intrinsics=_rescale_trunk_intrinsics_square(
                start.intrinsics,
                grid_hw=(start.depth.shape[1], start.depth.shape[2]),
                image_size_wh=np.array([rgb.shape[1::-1] for rgb in rgb_list], dtype=np.int64),
            ),
        )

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
        for timestamp, frameset in enumerate(framesets):
            for camera, (rgb, first) in enumerate(zip(frameset, framesets[0], strict=True)):
                if rgb.shape != first.shape:
                    raise ValueError(
                        f"timestamp {timestamp}, camera {camera} is {rgb.shape[1]}x{rgb.shape[0]}, "
                        f"but {first.shape[1]}x{first.shape[0]} at timestamp 0"
                    )

        config: Config = dmap_config("shared" if focal == "shared" else "per-photo", Compute(memory=memory, feature_cache_gib=2.0))
        matched: list[MatchedTimestamp] = []
        for rgb_list in framesets:
            timestamp_matches: MatchedTimestamp | None = self._match_timestamp(rgb_list, config)
            if timestamp_matches is not None:
                matched.append(timestamp_matches)
            torch.cuda.empty_cache()
        if not matched:
            raise UnsupportedPhotosError("no timestamp had enough overlap to calibrate the rig")
        self.unload()  # the solve of all timestamps together needs the memory

        init_poses, init_intrinsics = robust_average_rig(
            np.stack([timestamp.world_T_cam for timestamp in matched]), np.stack([timestamp.intrinsics for timestamp in matched])
        )
        # Each timestamp has LoopMap's own scale: bring its depths to that of the average rig.
        scaled_inputs: list[DenseInputs] = []
        camera_ids: list[Int64[ndarray, "_"]] = []
        for timestamp in matched:
            own: Float64[ndarray, "v 4 4"] = timestamp.world_T_cam[timestamp.camera_ids]
            average: Float64[ndarray, "v 4 4"] = init_poses[timestamp.camera_ids]
            try:
                scale, _, _ = _umeyama_sim3(own[:, :3, 3], average[:, :3, 3], src_rots=own[:, :3, :3], dst_rots=average[:, :3, :3])
            except ValueError:
                continue
            inputs: DenseInputs = timestamp.inputs
            scaled_inputs.append(
                replace(
                    inputs,
                    pixel_rc=inputs._stored_rc,
                    depth0=np.asarray(inputs.depth0, dtype=np.float64) * scale,
                    depth_ff=np.asarray(inputs.depth_ff, dtype=np.float64) * scale,
                )
            )
            camera_ids.append(timestamp.camera_ids)
        if not scaled_inputs:
            raise UnsupportedPhotosError("no timestamp had valid non-degenerate camera baselines for shared-rig BA")

        with unified_memory_mem_get_info():
            return solve_shared_rig_ba(
                scaled_inputs,
                camera_ids,
                init_world_T_cam=init_poses,
                init_intrinsics=init_intrinsics,
                image_size_wh=np.array([rgb.shape[1::-1] for rgb in framesets[0]], dtype=np.int64),
                focal=focal,
                max_iterations=max_iterations,
            )
