"""Fixed-rig depth prediction via LoopMap front end and DMap's frozen-camera dense solver.

Given externally calibrated fixed cameras (``K``, ``world_T_cam``), each timestamp runs
LoopMap + DMap's dense matcher, aligns LoopMap's arbitrary scene scale to the fixed rig
via the median pairwise camera-centre distance ratio, and calls upstream
``dmap.depth.frozen.run_frozen_dense`` (frozen depth solve -> uncertainty calibration ->
per-view prior scaling -> Cauchy IRLS blend -> projective multi-view fusion).
"""

from __future__ import annotations

import gc
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from PIL import Image
from torch import Tensor

from monopriors.models.rig_depth.base_rig_depth import (
    BaseRigDepthPredictor,
    BaseRigDepthPredictorConfig,
    RigDepthPrediction,
)
from monopriors.models.rig_depth.undistort import (
    DistortedCamera,
    UndistortedRigViews,
    remap_depth_to_original,
    undistort_rig_views,
)

DMapMemoryMode: TypeAlias = Literal["auto", "default", "lean", "offload"]
DMapBaStride: TypeAlias = Literal[1, 2, 4]


@dataclass(frozen=True, slots=True)
class DistortedRigDepthPrediction:
    """Metric depth prediction for a rig whose source cameras carry lens distortion."""

    prediction: RigDepthPrediction
    """Depth, confidence, mask, and scale on the undistorted pinhole grid."""
    undistorted: UndistortedRigViews
    """The undistorted pinhole images, intrinsics ``k_pinhole``, rays, and remap tables."""
    depth_original_m: Float32[ndarray, "s h w"] | None = None
    """Depth mapped back to the original distorted pixels; ``None`` when ``map_to_original=False``."""
    confidence_original: Float32[ndarray, "s h w"] | None = None
    """Confidence mapped back to the original distorted pixels; ``None`` when ``map_to_original=False``."""


def pinhole_intrinsics_from_rays(
    rays: Float32[ndarray, "s h w 3"],
    *,
    max_residual_px: float = 0.5,
) -> Float64[ndarray, "s 3 3"]:
    """Recover per-view pinhole ``K`` matrices from OpenCV camera-frame unit rays.

    Uses the pixel-centre convention ``(col + 0.5, row + 0.5)`` matching
    :func:`monopriors.models.rig_depth.rays.unit_rays`.

    Args:
        rays: Camera-frame unit rays, ``Float32[ndarray, "s h w 3"]``.
        max_residual_px: Maximum allowed pinhole reprojection residual in pixels; larger
            residuals indicate non-pinhole distortion.

    Returns:
        Pinhole intrinsics matrices, ``Float64[ndarray, "s 3 3"]``.

    Raises:
        ValueError: If a view lacks valid forward rays or deviates from a pinhole model
            by more than ``max_residual_px``.
    """
    num_views: int = rays.shape[0]
    height: int = rays.shape[1]
    width: int = rays.shape[2]
    u_grid: Float64[ndarray, "h w"]
    v_grid: Float64[ndarray, "h w"]
    u_grid, v_grid = np.meshgrid(
        np.arange(width, dtype=np.float64) + 0.5,
        np.arange(height, dtype=np.float64) + 0.5,
        indexing="xy",
    )
    intrinsics: Float64[ndarray, "s 3 3"] = np.tile(np.eye(3, dtype=np.float64), (num_views, 1, 1))
    for view in range(num_views):
        r_view: Float64[ndarray, "h w 3"] = rays[view].astype(np.float64)
        valid: Bool[ndarray, "h w"] = np.isfinite(r_view).all(axis=-1) & (r_view[..., 2] > 1e-3)
        if int(valid.sum()) < 4:
            raise ValueError(f"view {view}: fewer than 4 valid forward rays to recover pinhole intrinsics")
        xn: Float64[ndarray, "n"] = r_view[valid, 0] / r_view[valid, 2]
        yn: Float64[ndarray, "n"] = r_view[valid, 1] / r_view[valid, 2]
        uv_u: Float64[ndarray, "n"] = u_grid[valid]
        uv_v: Float64[ndarray, "n"] = v_grid[valid]

        # Exact 1D least squares: u = fx * xn + cx, v = fy * yn + cy.
        xn_mean: float = float(xn.mean())
        yn_mean: float = float(yn.mean())
        u_mean: float = float(uv_u.mean())
        v_mean: float = float(uv_v.mean())
        dx: Float64[ndarray, "n"] = xn - xn_mean
        dy: Float64[ndarray, "n"] = yn - yn_mean
        var_x: float = float(np.dot(dx, dx))
        var_y: float = float(np.dot(dy, dy))
        if var_x <= 1e-12 or var_y <= 1e-12:
            raise ValueError(f"view {view}: degenerate ray field cannot determine pinhole focal length")
        fx: float = float(np.dot(dx, uv_u - u_mean) / var_x)
        fy: float = float(np.dot(dy, uv_v - v_mean) / var_y)
        cx: float = u_mean - fx * xn_mean
        cy: float = v_mean - fy * yn_mean
        if fx <= 0.0 or fy <= 0.0:
            raise ValueError(f"view {view}: recovered non-positive focal length ({fx:.2f}, {fy:.2f})")

        res_u: float = float(np.max(np.abs(fx * xn + cx - uv_u)))
        res_v: float = float(np.max(np.abs(fy * yn + cy - uv_v)))
        max_res: float = max(res_u, res_v)
        if max_res > max_residual_px:
            raise ValueError(
                f"view {view}: ray field deviates from a pinhole model by {max_res:.2f} px "
                f"(limit {max_residual_px:.2f} px); undistort images to pinhole before DMapRigDepthPredictor"
            )
        intrinsics[view, 0, 0] = fx
        intrinsics[view, 1, 1] = fy
        intrinsics[view, 0, 2] = cx
        intrinsics[view, 1, 2] = cy
    return intrinsics


def scale_from_camera_centers(
    fixed_world_T_cam: Float64[ndarray, "s 4 4"],
    predicted_world_T_cam: Float64[ndarray, "s 4 4"],
    *,
    min_baseline_m: float = 1e-4,
) -> float:
    """Estimate metric scene scale from pairwise camera-centre baseline ratios.

    Computes ``median_{i < j} ||C_i^fixed - C_j^fixed|| / ||C_i^pred - C_j^pred||``,
    which is robust to an occasional misplaced predicted camera when ``s >= 3``.

    Args:
        fixed_world_T_cam: Caller-supplied fixed camera-to-world poses, ``Float64[ndarray, "s 4 4"]``.
        predicted_world_T_cam: Front-end predicted camera-to-world poses, ``Float64[ndarray, "s 4 4"]``.
        min_baseline_m: Minimum fixed baseline in metres for a camera pair to vote.

    Returns:
        Positive metric scale factor ``s_t`` such that ``D_metric ≈ s_t * D_pred``.

    Raises:
        ValueError: If fewer than two cameras are given or no valid non-degenerate baseline pair exists.
    """
    num_views: int = fixed_world_T_cam.shape[0]
    if num_views < 2 or predicted_world_T_cam.shape[0] != num_views:
        raise ValueError(f"scale_from_camera_centers requires at least 2 matching cameras, got {num_views}")
    c_fixed: Float64[ndarray, "s 3"] = fixed_world_T_cam[:, :3, 3]
    c_pred: Float64[ndarray, "s 3"] = predicted_world_T_cam[:, :3, 3]

    i_idx, j_idx = np.triu_indices(num_views, k=1)
    d_fixed: Float64[ndarray, "p"] = np.linalg.norm(c_fixed[i_idx] - c_fixed[j_idx], axis=-1)
    d_pred: Float64[ndarray, "p"] = np.linalg.norm(c_pred[i_idx] - c_pred[j_idx], axis=-1)
    valid: Bool[ndarray, "p"] = np.isfinite(d_fixed) & np.isfinite(d_pred) & (d_fixed >= min_baseline_m) & (d_pred > 1e-8)
    if not valid.any():
        raise ValueError("scale_from_camera_centers requires at least two distinct camera centres with non-zero baseline")
    ratios: Float64[ndarray, "k"] = d_fixed[valid] / d_pred[valid]
    scale: float = float(np.median(ratios))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"computed invalid scene scale {scale}")
    return scale


def sigma_to_confidence(
    sigma: Float32[Tensor, "s h w"],
    depth_m: Float32[Tensor, "s h w"],
    *,
    eps: float = 1e-4,
) -> Float32[Tensor, "s h w"]:
    """Convert DMap relative depth uncertainty ``sigma`` to positive confidence (larger = more reliable)."""
    valid: Bool[Tensor, "s h w"] = torch.isfinite(depth_m) & (depth_m > 0.0) & torch.isfinite(sigma) & (sigma >= 0.0)
    safe_sigma: Float32[Tensor, "s h w"] = torch.where(valid, sigma.clamp_min(0.0), torch.ones_like(sigma))
    return torch.where(valid, 1.0 / (safe_sigma + eps), torch.zeros_like(sigma)).to(torch.float32)


def build_solved_cameras(
    *,
    names: tuple[str, ...],
    fixed_world_T_cam: Float64[ndarray, "s 4 4"],
    init_world_T_cam: Float64[ndarray, "s 4 4"],
    intrinsics: Float64[ndarray, "s 3 3"],
    image_size_wh: Float64[ndarray, "s 2"],
) -> Any:
    """Build upstream ``dmap.pipeline.solve.SolvedCameras`` from fixed pinhole ``K`` and ``world_T_cam``."""
    from dmap.pipeline.solve import SolvedCameras
    from dsolve import CameraRows
    from dsolve.geometry import se3_rows_from_matrix

    num_views: int = len(names)
    params: Float64[ndarray, "s 4"] = np.column_stack(
        [intrinsics[:, 0, 0], intrinsics[:, 1, 1], intrinsics[:, 0, 2], intrinsics[:, 1, 2]]
    )
    cameras = CameraRows(params=params, image_size=np.asarray(image_size_wh, dtype=np.float64))
    return SolvedCameras(
        names=tuple(names),
        initial=se3_rows_from_matrix(init_world_T_cam),
        world_from_cam=se3_rows_from_matrix(fixed_world_T_cam),
        camera_model="PINHOLE",
        cameras=cameras,
        camera_of_view=np.arange(num_views, dtype=np.int64),
    )


def _needs_wide_angle_calibrator(solved: Any) -> bool:
    """Return True when any view has no neighbour inside upstream ``SigmaCalibrator``'s 60-deg cone."""
    from dsolve.geometry import matrix_from_se3_rows

    world_T_cam: Float64[ndarray, "s 3 4"] = matrix_from_se3_rows(np.asarray(solved.world_from_cam, dtype=np.float64))
    z_axes: Float64[ndarray, "s 3"] = world_T_cam[:, :3, 2]
    cos_mat: Float64[ndarray, "s s"] = z_axes @ z_axes.T
    np.fill_diagonal(cos_mat, -2.0)
    return bool(len(z_axes) >= 2 and not bool((cos_mat > 0.5).any(axis=1).all()))


def _build_wide_angle_calibrator(min_cos: float = -0.5) -> Any:
    """Build a ``SigmaCalibrator`` subclass that accepts wide-angle inward studio rigs (up to 120 deg).

    Upstream ``dmap.depth.calibrate.sample_pairs`` restricts neighbour views to ``Z[i] @ Z[j] > 0.5``
    (60 degrees), which rejects 90-degree inward room-capture rigs such as FORM-HOI. This subclass
    only relaxes the neighbour cosine gate when the rig has no 60-degree pairs, leaving every other
    step of upstream sigma calibration, blending, and fusion untouched.
    """
    from dmap.depth.calibrate import (
        CalPairs,
        SigmaCalibrator,
        bilinear,
        k_and_shrink,
        query_cells,
        working_dtype,
    )
    from dsolve import Refusal, Refused

    class _WideAngleSigmaCalibrator(SigmaCalibrator):
        def prepare_pairs(self, bank: Any, rng: np.random.Generator, *, observed_only: bool = False) -> CalPairs:
            k_val, sig, shrink = k_and_shrink(bank, views_per_piece=self.views_per_piece)
            dt_bank, dev = bank.depths, bank.device
            dtype = working_dtype(self.pair_precision)
            storage_dtype = working_dtype(self.depth_storage)
            n_views, h_grid, w_grid = dt_bank.shape
            r64 = bank.R.astype(self.pair_precision)
            t64 = bank.t.astype(self.pair_precision)
            k64 = bank.K.astype(self.pair_precision)
            size64 = bank.image_size.astype(self.pair_precision)
            okt = query_cells(bank, sig, observed_only=observed_only)
            ok = okt.cpu().numpy()
            cam = bank.camera
            reach = None if cam is None else cam.reach(bank.image_size)
            centers = -np.einsum("nji,nj->ni", r64, t64)
            z_axes = r64[:, 2, :]
            q_per_view: int = int(np.ceil(self.per_scene / n_views))
            draws = [rng.choice(np.flatnonzero(ok[i]), min(q_per_view, int(ok[i].sum())), replace=False) for i in range(n_views)]
            lens = np.asarray([len(d) for d in draws], dtype=np.int64)
            if int(lens.sum()) == 0 or (observed_only and int(lens.sum()) < max(self.min_query, 1)):
                raise Refused([Refusal("data", "calibrate.sample_pairs", f"n_query={int(lens.sum())}", "too few query pixels", "provide valid depth")])
            offs = np.concatenate([[0], np.cumsum(lens)])
            allidx = np.concatenate(draws)
            yx = torch.as_tensor(np.stack([allidx // w_grid, allidx % w_grid]), device=dev)
            rg = torch.as_tensor(r64, device=dev)
            tg = torch.as_tensor(t64, device=dev)
            q_sig, q_sh, masks, vals, qi = [], [], [], [], []
            for i in range(n_views):
                y = yx[0, offs[i] : offs[i + 1]]
                x = yx[1, offs[i] : offs[i + 1]]
                base = int(offs[i])
                d = dt_bank[i, y, x].to(dtype)
                u = (x.to(dtype) + 0.5) * size64[i, 0] / w_grid
                v = (y.to(dtype) + 0.5) * size64[i, 1] / h_grid
                ki = k64[i]
                if cam is None:
                    xc = torch.stack([(u - ki[0, 2]) / ki[0, 0] * d, (v - ki[1, 2]) / ki[1, 1] * d, d], -1)
                    oki = torch.ones_like(d, dtype=torch.bool)
                else:
                    rx, ry, oki = cam.lift(i, u, v)
                    xc = torch.stack([rx * d, ry * d, d], -1)
                xw = (xc - tg[i]) @ rg[i]
                q_sig.append(sig[i, y, x])
                q_sh.append(shrink[i, y, x])
                # Prefer upstream 60-deg neighbours when available for this view; otherwise allow up to 120 deg.
                order_j = np.argsort(np.linalg.norm(centers - centers[i], axis=1))
                cand = [j for j in order_j if j != i and float(z_axes[i] @ z_axes[j]) > 0.5][: self.neighbours]
                if not cand:
                    cand = [j for j in order_j if j != i and float(z_axes[i] @ z_axes[j]) > min_cos][: self.neighbours]
                for j in cand:
                    kj = k64[j]
                    y_j = xw @ rg[j].T + tg[j]
                    z_j = y_j[:, 2]
                    if cam is None:
                        gx = (kj[0, 0] * y_j[:, 0] / z_j + kj[0, 2]) * w_grid / size64[j, 0] - 0.5
                        gy = (kj[1, 1] * y_j[:, 1] / z_j + kj[1, 2]) * h_grid / size64[j, 1] - 0.5
                        okp = torch.ones_like(z_j, dtype=torch.bool)
                    else:
                        pu, pv, okp = cam.project(j, y_j[:, 0], y_j[:, 1], z_j, reach)
                        gx = pu * w_grid / size64[j, 0] - 0.5
                        gy = pv * h_grid / size64[j, 1] - 0.5
                    dj, okj = bilinear(dt_bank[j], gx, gy, 0.02, storage_dtype)
                    okj &= (z_j > 0) & okp & oki
                    nx = gx.round().long().clamp(0, w_grid - 1)
                    ny = gy.round().long().clamp(0, h_grid - 1)
                    sj = sig[j, ny, nx].to(dtype)
                    okj &= okt[j, ny, nx]
                    t_ji = t64[j] - r64[j] @ r64[i].T @ t64[i]
                    a = 1.0 - t_ji[2] / z_j
                    delta = torch.log(z_j) - torch.log(dj)
                    masks.append(okj)
                    vals.append(torch.stack([a, delta, sj, shrink[j, ny, nx].to(dtype)]))
                    qi.append(base + np.arange(int(lens[i])))
            if not masks:
                raise Refused([Refusal("data", "calibrate.sample_pairs", f"views={n_views}, pairs=0", "no compatible neighbour views", "provide >=2 overlapping views")])
            q_dict = {"sig": torch.cat(q_sig).cpu().numpy().astype(np.float64), "sh": torch.cat(q_sh).cpu().numpy().astype(np.float64)}
            m_all = torch.cat(masks)
            v_all = torch.cat(vals, 1)[:, m_all].cpu().numpy()
            p_dict: dict[str, Any] = {
                "qi": np.concatenate(qi)[m_all.cpu().numpy()].astype(np.int64),
                **{key: v_all[row].astype(np.float64) for row, key in enumerate(("a", "delta", "sig_j", "sh_j"))},
            }
            p_dict["in_gate"] = np.abs(p_dict["delta"]) < self.gate
            n_pairs = len(p_dict["delta"])
            if n_pairs == 0 or not bool(p_dict["in_gate"].any()):
                raise Refused([Refusal("data", "calibrate.sample_pairs", f"n_pairs={n_pairs}", "no in-gate cross-view pairs", "check scene overlap and depths")])
            return CalPairs(q_dict, p_dict, float(k_val), len(q_dict["sig"]), n_pairs, float(100 * (1 - p_dict["in_gate"].mean())), observed_only)

    return _WideAngleSigmaCalibrator()


def solve_frozen_rig_depth(
    output: Any,
    *,
    solved: Any,
    scale: float,
    device: str = "cuda",
    solver: Any = None,
    preset: Any = None,
    views_per_solve: int | None = 2,
    visibility: bool = False,
    fuser: Any = None,
) -> tuple[Any, Any]:
    """Run upstream DMap frozen depth solve, uncertainty calibration, blending, and fusion.

    Args:
        output: Dense correspondences and LoopMap depth priors from DMap's front end.
        solved: Externally supplied fixed rig cameras.
        scale: Metric scale factor ``s_t`` mapping LoopMap's depth prior to the fixed rig.
        device: Execution device (``"cuda"`` in production; ``"cpu"`` supported with a CPU fuser).
        solver: Optional reusable compiled ``DenseSolver``.
        preset: Optional ``DensePreset`` override (defaults to ``frozen_preset("PINHOLE")``).
        views_per_solve: Host views per frozen solve batch; smaller values reduce peak VRAM.
        visibility: Enable visibility-violation filtering in ``DepthFuser``.
        fuser: Optional custom fuser stage; defaults to upstream ``DepthFuser``.

    Returns:
        Upstream ``(FrozenSolve, DensePrepResult)`` pair.
    """
    from dmap.depth.frozen import FrontEndSource, run_frozen_dense
    from dmap.depth.fusion import DepthFuser, FusionConfig
    from dmap.depth.scene import frozen_solver

    source = FrontEndSource(output, preset=preset, device=device, solved=solved, scale=scale)
    active_solver = solver if solver is not None else frozen_solver(solved.camera_model, device)
    active_fuser = fuser if fuser is not None else DepthFuser(FusionConfig(visibility=visibility), time_stages=False)
    calibrator: Any | None = _build_wide_angle_calibrator() if _needs_wide_angle_calibrator(solved) else None
    fs, res = run_frozen_dense(
        source,  # pyrefly: ignore  # bad-argument-type — upstream FrontEndSource.names property vs MatchSource protocol
        np.random.default_rng(0),
        solver=active_solver,
        views_per_solve=views_per_solve,
        device=device,
        calibrator=calibrator,
        fuser=active_fuser,
    )
    return fs, res


@dataclass
class DMapRigConfig(BaseRigDepthPredictorConfig):
    """Configuration for fixed-rig metric depth via LoopMap + DMap frozen dense solve."""

    local_files_only: bool = False
    """Require LoopMap, DMap matcher, and RoMa refiner weights to exist in local caches."""
    ba_stride: DMapBaStride = 2
    """Match-grid stride relative to the refiner canvas (1 = full LoopMap canvas, 2 = half, 4 = quarter)."""
    hr_refine: bool = False
    """Enable DMap's 2x high-resolution refiner cascade (higher memory; disables cycle filter)."""
    pairs_per_view: int = 8
    """Maximum directed match pairs per view in the overlap graph."""
    views_per_solve: int | None = 2
    """Host views solved per frozen-depth batch (lower reduces peak VRAM on 12 GB GPUs)."""
    memory: DMapMemoryMode = "lean"
    """DMap front-end memory preset (``lean`` / ``offload`` keep peak VRAM well under 11 GB)."""
    feature_cache_gib: float = 2.0
    """Refiner feature cache budget in GiB when ``memory`` is ``lean`` or ``offload``."""
    visibility: bool = False
    """Mask pixels with cross-view free-space visibility violations in projective fusion."""
    cycle_filter_px: float | None = 3.0
    """Forward-backward cycle consistency threshold in pixels (ignored when ``hr_refine=True``)."""

    def setup(self, device: Literal["cpu", "cuda"]) -> "DMapRigDepthPredictor":
        """Build the configured fixed-rig DMap depth predictor on ``device``."""
        return DMapRigDepthPredictor(device=device, config=self)


class DMapRigDepthPredictor(BaseRigDepthPredictor):
    """Calibrated fixed-rig depth predictor backed by LoopMap + DMap's frozen dense solver."""

    def __init__(self, device: Literal["cpu", "cuda"], config: DMapRigConfig | None = None) -> None:
        if device != "cuda" or not torch.cuda.is_available():
            raise ValueError(
                "DMapRigDepthPredictor requires a CUDA GPU (DMap's matcher and projective fuser use Triton kernels)"
            )
        from dsolve.compiler.kernel.backend import cuda_arch, prepare_lowering

        from monopriors.models.multiview.dmap_refinement import CheckpointFiles, checkpoint_files

        self.config: DMapRigConfig = config or DMapRigConfig()
        self.device: torch.device = torch.device(device)
        files: CheckpointFiles = checkpoint_files(local_files_only=self.config.local_files_only)
        from dmap.matcher.weights import REGISTRY

        self._links = tempfile.TemporaryDirectory(prefix="dmap-rig-weights-")
        trunk: Path = Path(self._links.name) / REGISTRY["loopmap"].filename
        trunk.symlink_to(files.trunk.resolve())
        self._files: CheckpointFiles = replace(files, trunk=trunk)
        self._models: dict[object, torch.nn.Module] = {}
        prepare_lowering(cuda_arch(self.device))

    def _dmap_config(self) -> Any:
        from dmap.config import Camera, Compute, Config, Matching

        cfg = self.config
        return Config(
            camera=Camera(model="PINHOLE", principal_point="held", turn="off", sharing="per-image"),
            matching=Matching(
                pairs_per_view=cfg.pairs_per_view,
                ba_stride=cfg.ba_stride,
                hr_refine=cfg.hr_refine,
                cycle_filter_px=None if cfg.hr_refine else cfg.cycle_filter_px,
            ),
            compute=Compute(memory=cfg.memory, feature_cache_gib=cfg.feature_cache_gib),
        )

    def __call__(
        self,
        images: UInt8[ndarray, "s h w 3"] | UInt8[Tensor, "s h w 3"],
        rays: Float32[ndarray, "s h w 3"],
        cam_types: Int64[ndarray, "s"],
        cam_T_ref: Float64[ndarray, "s 4 4"] | None,
    ) -> RigDepthPrediction:
        """Predict metric z-depth and per-pixel confidence for a fixed calibrated pinhole rig.

        Args:
            images: Synchronized RGB views at shared resolution, ``UInt8[ndarray | Tensor, "s h w 3"]``.
            rays: OpenCV camera-frame unit rays at pixel centres, ``Float32[ndarray, "s h w 3"]``.
            cam_types: Camera type ids (all must be ``1`` = pinhole), ``Int64[ndarray, "s"]``.
            cam_T_ref: Fixed camera-to-reference (``world_T_cam``) poses, ``Float64[ndarray, "s 4 4"]``.

        Returns:
            ``RigDepthPrediction`` at input resolution ``(s, h, w)`` on ``self.device``.

        Raises:
            ValueError: If fewer than 2 views, ``cam_T_ref`` is ``None``, or any camera is not pinhole.
        """
        num_views: int = images.shape[0]
        height: int = images.shape[1]
        width: int = images.shape[2]
        if num_views < 2:
            raise ValueError(f"DMapRigDepthPredictor requires at least two views, got {num_views}")
        if cam_T_ref is None:
            raise ValueError("DMapRigDepthPredictor requires fixed camera poses in cam_T_ref")
        if rays.shape != (num_views, height, width, 3) or cam_types.shape != (num_views,) or cam_T_ref.shape != (num_views, 4, 4):
            raise ValueError("images, rays, cam_types, and cam_T_ref must have matching view and image dimensions")
        if np.any(cam_types != 1):
            raise ValueError(
                "DMapRigDepthPredictor supports pinhole views (cam_types == 1); undistort fisheye views to pinhole first"
            )

        fixed_k: Float64[ndarray, "s 3 3"] = pinhole_intrinsics_from_rays(rays)
        fixed_world_T_cam: Float64[ndarray, "s 4 4"] = np.asarray(cam_T_ref, dtype=np.float64)
        rgb_np: UInt8[ndarray, "s h w 3"] = (
            images.detach().cpu().numpy() if isinstance(images, Tensor) else np.asarray(images, dtype=np.uint8)
        )

        from dmap.pipeline.reconstruct import photo_headers
        from dmap.pipeline.resolution import resolve_scene
        from dmap.pipeline.scene import FrontEnd, fit_photos, load_front_end, run_front_end
        from dsolve import Refused

        from monopriors.models.multiview.dmap_refinement import (
            LoopMapWithStart,
            SceneGeometry,
            unified_memory_mem_get_info,
        )

        dev_str: str = str(self.device)
        with unified_memory_mem_get_info(self.device), tempfile.TemporaryDirectory(prefix="dmap-rig-photos-") as folder:
            root: Path = Path(folder)
            photos_dir: Path = root / "photos"
            photos_dir.mkdir()
            names: tuple[str, ...] = tuple(f"{index:06d}.bmp" for index in range(num_views))
            for name, rgb in zip(names, rgb_np, strict=True):
                Image.fromarray(rgb).save(photos_dir / name)

            scene = resolve_scene(self._dmap_config(), photo_headers(photos_dir))
            canvas_wh: tuple[int, int] = scene.photos.frame.details()["canvas_wh"]
            held_bytes: int = sum(
                tensor.nbytes for model in self._models.values() for tensor in (*model.parameters(), *model.buffers())
            )
            pipeline = fit_photos(
                scene.pipeline, LoopMapWithStart, [(num_views, canvas_wh)], None, dev_str, held_bytes=held_bytes
            )
            front_end: FrontEnd = load_front_end(
                pipeline,
                trunk_weights=self._files.trunk,
                matcher_weights=self._files.matcher,
                refiner_weights=self._files.refiner,
                refiner_compile="fused",
                device=dev_str,
                trunk=f"{LoopMapWithStart.__module__}:{LoopMapWithStart.__name__}",
                held=self._models,
            )
            trunk = front_end.trunk
            assert isinstance(trunk, LoopMapWithStart)
            try:
                use_hr: bool = self.config.hr_refine
                output, record = run_front_end(
                    front_end,
                    pipeline,
                    photos_dir,
                    "",
                    root / "init",
                    frame=scene.photos.frame,
                    device=dev_str,
                    dense=use_hr,
                    store_grid=not use_hr,
                )
                assert trunk.start is not None
                start: SceneGeometry = trunk.start
            finally:
                trunk.start = None

            dense_output = record.dense if (self.config.hr_refine and record.dense is not None) else output
            scale_t: float = scale_from_camera_centers(fixed_world_T_cam, start.world_T_cam)
            size_wh: Float64[ndarray, "s 2"] = np.tile(np.array([[float(width), float(height)]], dtype=np.float64), (num_views, 1))
            solved = build_solved_cameras(
                names=names,
                fixed_world_T_cam=fixed_world_T_cam,
                init_world_T_cam=start.world_T_cam,
                intrinsics=fixed_k,
                image_size_wh=size_wh,
            )
            try:
                _, prep = solve_frozen_rig_depth(
                    dense_output,
                    solved=solved,
                    scale=scale_t,
                    device=dev_str,
                    views_per_solve=self.config.views_per_solve,
                    visibility=self.config.visibility,
                )
            except Refused as error:
                print(f"DMapRigDepthPredictor: frozen dense fusion refused ({error}); falling back to scaled LoopMap depth")
                fallback_depth: Float32[Tensor, "s h w"] = F.interpolate(
                    torch.from_numpy(start.depth * np.float32(scale_t)).to(self.device)[:, None],
                    size=(height, width),
                    mode="nearest-exact",
                )[:, 0]
                zeros: Float32[Tensor, "s h w"] = torch.zeros_like(fallback_depth)
                return RigDepthPrediction(depth_m=fallback_depth, confidence=zeros, mask=zeros, scale=scale_t)

            fused_depth: Float32[Tensor, "s gh gw"] = prep.fusion.depths.to(self.device, dtype=torch.float32)
            fused_sigma: Float32[Tensor, "s gh gw"] = prep.fusion.sigma.to(self.device, dtype=torch.float32)
            fused_support: Float32[Tensor, "s gh gw"] = prep.fusion.n_support.to(self.device, dtype=torch.float32)
            valid_fused: Tensor = (
                torch.isfinite(fused_depth)
                & (fused_depth > 0.0)
                & torch.isfinite(fused_sigma)
                & (fused_sigma > 0.0)
                & (fused_support > 0.0)
            )
            fused_conf: Float32[Tensor, "s gh gw"] = torch.where(
                valid_fused, sigma_to_confidence(fused_sigma, fused_depth), torch.zeros_like(fused_depth)
            )
            fused_mask: Float32[Tensor, "s gh gw"] = valid_fused.to(torch.float32)

        if fused_depth.shape[1:] != (height, width):
            fused_depth = F.interpolate(fused_depth[:, None], size=(height, width), mode="nearest-exact")[:, 0]
            fused_conf = F.interpolate(fused_conf[:, None], size=(height, width), mode="nearest-exact")[:, 0]
            fused_mask = F.interpolate(fused_mask[:, None], size=(height, width), mode="nearest-exact")[:, 0]

        return RigDepthPrediction(
            depth_m=fused_depth.contiguous(),
            confidence=fused_conf.contiguous(),
            mask=fused_mask.contiguous(),
            scale=scale_t,
        )

    def predict_distorted(
        self,
        images: UInt8[ndarray, "s h w 3"],
        cameras: Sequence[DistortedCamera],
        cam_T_ref: Float64[ndarray, "s 4 4"],
        *,
        alpha: float = 0.0,
        map_to_original: bool = True,
    ) -> DistortedRigDepthPrediction:
        """Undistort a rig with lens distortion, predict pinhole depth, and optionally map back.

        Args:
            images: Synchronized source RGB frames (distorted), ``UInt8[ndarray, "s h w 3"]``.
            cameras: Per-view :class:`DistortedCamera` models (pinhole, Brown-Conrady, or KB4).
            cam_T_ref: Fixed camera-to-reference (``world_T_cam``) poses, ``Float64[ndarray, "s 4 4"]``.
            alpha: Free scaling parameter in ``[0, 1]`` for undistortion (``0.0`` crops black borders).
            map_to_original: Also remap depth and confidence back onto the original distorted pixels.

        Returns:
            :class:`DistortedRigDepthPrediction` with pinhole depth, ``k_pinhole``, and optional
            original-pixel depth and confidence.
        """
        undistorted: UndistortedRigViews = undistort_rig_views(images, cameras, alpha=alpha)
        prediction: RigDepthPrediction = self(
            undistorted.images, undistorted.rays, undistorted.cam_types, cam_T_ref
        )
        depth_orig: Float32[ndarray, "s h w"] | None = None
        conf_orig: Float32[ndarray, "s h w"] | None = None
        if map_to_original:
            mapped = remap_depth_to_original(
                prediction.depth_m.detach().cpu().numpy(),
                undistorted,
                confidence_pinhole=prediction.confidence.detach().cpu().numpy(),
            )
            depth_orig = mapped[0]
            conf_orig = mapped[1]
        return DistortedRigDepthPrediction(
            prediction=prediction,
            undistorted=undistorted,
            depth_original_m=depth_orig,
            confidence_original=conf_orig,
        )

    def unload(self) -> None:
        """Free loaded front-end models from GPU memory; the next call reloads them."""
        self._models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def close(self) -> None:
        """Release GPU memory and temporary checkpoint symlink folder."""
        self.unload()
        self._links.cleanup()
