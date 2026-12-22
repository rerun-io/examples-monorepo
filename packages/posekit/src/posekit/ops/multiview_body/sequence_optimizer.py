"""Whole-sequence multiview MHR optimizer following FORM-HOI (arXiv:2612.15683v2 Sec. 4.1).

Reconstructs a temporally smooth, kinematically consistent MHR sequence in world coordinates from per-view
SAM 3D Body predictions:
- World-frame initialization via sign-invariant quaternion averaging (3-DoF) and circular averaging (1-DoF),
  with best-agreeing-view fallback and 10-frame hysteresis when views disagree.
- Joint whole-sequence optimization of shared identity shape ``beta`` and ``scale``, plus per-frame world
  translation ``p_t``, continuous 6D world root rotation ``r_t``, continuous 260D body pose (CompactPose layout),
  and 108D hand PCA pose ``h_t``.
- Direct 2D Geman-McClure reprojection loss weighted by occlusion ``w_ctk`` and 5-group anatomical weights
  evaluated in 64-frame chunks, plus temporal smoothness ``lambda_temp = 2.0``. No noisy 3D triangulation loss.
"""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float, Float32, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation, Slerp
from torch import Tensor

from posekit.models.sam3d_body import MhrBodyModel
from posekit.ops.multiview_body.losses import (
    GemanMcClureReprojectionLoss,
    SequenceAccelerationLoss,
    SequenceTemporalLoss,
    mhr70_anatomical_weights,
)
from posekit.ops.multiview_body.mhr_output import expect_mhr_tensor_tuple, expect_mhr_vertices

# Exact CompactPose ("body") index partition matching sam_3d_body.models.modules.mhr_utils.
BODY_3DOF_TRIPLES: tuple[tuple[int, int, int], ...] = (
    (0, 2, 4), (6, 8, 10), (12, 13, 14), (15, 16, 17), (18, 19, 20), (21, 22, 23),
    (24, 25, 26), (27, 28, 29), (34, 35, 36), (37, 38, 39), (44, 45, 46), (53, 54, 55),
    (64, 65, 66), (85, 69, 73), (86, 70, 79), (87, 71, 82), (88, 72, 76), (91, 92, 93),
    (112, 96, 100), (113, 97, 106), (114, 98, 109), (115, 99, 103), (130, 131, 132),
)
BODY_1DOF_INDICES: tuple[int, ...] = (
    1, 3, 5, 7, 9, 11, 30, 31, 32, 33, 40, 41, 42, 43, 47, 48, 49, 50, 51, 52,
    56, 57, 58, 59, 60, 61, 62, 63, 67, 68, 74, 75, 77, 78, 80, 81, 83, 84, 89, 90,
    94, 95, 101, 102, 104, 105, 107, 108, 110, 111, 116, 117, 118, 119, 120, 121, 122, 123,
)
BODY_TRANS_INDICES: tuple[int, ...] = (124, 125, 126, 127, 128, 129)
BODY_LOWER_BODY_INDICES: tuple[int, ...] = (44, 45, 46, 47, 48, 52, 53, 54, 55, 56, 57, 61, 116, 119, 120, 123, 128, 129)
"""MHR body-pose indices driving hips-to-feet (upleg, lowleg, foot, ball)."""

MHR_ROOT_PIVOT_M: tuple[float, float, float] = (0.0, 0.923987, 0.0)
"""Joint-1 root pivot in MHR local metres (verified against ``assets/mhr_model.pt`` to <1 um)."""

_FLAT_3DOF_INDICES: tuple[int, ...] = tuple(idx for triple in BODY_3DOF_TRIPLES for idx in triple)
_RESTORE_ORDER: tuple[int, ...] = tuple(
    int(i) for i in np.argsort(np.asarray(_FLAT_3DOF_INDICES + BODY_1DOF_INDICES + BODY_TRANS_INDICES, dtype=np.int64))
)


def rotmat_to_rot6d(rotmat: Float32[Tensor, "*batch 3 3"]) -> Float32[Tensor, "*batch 6"]:
    """Pack first two columns of a rotation matrix into 6D continuous coordinates (Zhou et al. / MHR order)."""
    return torch.cat((rotmat[..., :, 0], rotmat[..., :, 1]), dim=-1)


def rot6d_to_rotmat(rot6d: Float32[Tensor, "*batch 6"]) -> Float32[Tensor, "*batch 3 3"]:
    """Gram-Schmidt orthonormalization from 6D (first two columns) to ``SO(3)``."""
    x_raw: Tensor = rot6d[..., :3]
    y_raw: Tensor = rot6d[..., 3:]
    x: Tensor = F.normalize(x_raw, dim=-1)
    z: Tensor = F.normalize(torch.cross(x, y_raw, dim=-1), dim=-1)
    y: Tensor = torch.cross(z, x, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def _xyz_euler_to_rot6d(euler: Float32[Tensor, "*batch 3"]) -> Float32[Tensor, "*batch 6"]:
    """Convert XYZ-Euler angles to MHR 6D rotation coordinates (matches ``batch6DFromXYZ``)."""
    rc: Tensor = torch.cos(euler)
    rs: Tensor = torch.sin(euler)
    cx, cy, cz = rc[..., 0], rc[..., 1], rc[..., 2]
    sx, sy, sz = rs[..., 0], rs[..., 1], rs[..., 2]
    col0: Tensor = torch.stack((cy * cz, cy * sz, -sy), dim=-1)
    col1: Tensor = torch.stack((-cx * sz + sx * sy * cz, cx * cz + sx * sy * sz, sx * cy), dim=-1)
    return torch.cat((col0, col1), dim=-1)


def _rot6d_to_xyz_euler(rot6d: Float32[Tensor, "*batch 6"]) -> Float32[Tensor, "*batch 3"]:
    """Convert MHR 6D rotation coordinates to XYZ-Euler angles (matches ``batchXYZfrom6D``)."""
    matrix: Tensor = rot6d_to_rotmat(rot6d)
    sy: Tensor = torch.sqrt(matrix[..., 0, 0] * matrix[..., 0, 0] + matrix[..., 1, 0] * matrix[..., 1, 0])
    singular: Tensor = (sy < 1e-6).to(dtype=matrix.dtype)
    x: Tensor = torch.atan2(matrix[..., 2, 1], matrix[..., 2, 2])
    y: Tensor = torch.atan2(-matrix[..., 2, 0], sy)
    z: Tensor = torch.atan2(matrix[..., 1, 0], matrix[..., 0, 0])
    xs: Tensor = torch.atan2(-matrix[..., 1, 2], matrix[..., 1, 1])
    zs: Tensor = torch.zeros_like(z)
    out_x: Tensor = x * (1.0 - singular) + xs * singular
    out_z: Tensor = z * (1.0 - singular) + zs * singular
    return torch.stack((out_x, y, out_z), dim=-1)


def body_pose_params_to_continuous(body_pose: Float32[Tensor, "*batch 133"]) -> Float32[Tensor, "*batch 260"]:
    """Map 133D MHR body pose parameters into continuous 260D (23x6D + 58x(sin,cos) + 6 trans)."""
    device: torch.device = body_pose.device
    idx_3dof: Int64[Tensor, "69"] = torch.tensor(_FLAT_3DOF_INDICES, dtype=torch.long, device=device)
    idx_1dof: Int64[Tensor, "58"] = torch.tensor(BODY_1DOF_INDICES, dtype=torch.long, device=device)
    idx_trans: Int64[Tensor, "6"] = torch.tensor(BODY_TRANS_INDICES, dtype=torch.long, device=device)
    euler_3dof: Tensor = body_pose[..., idx_3dof].unflatten(-1, (-1, 3))
    cont_3dof: Tensor = _xyz_euler_to_rot6d(euler_3dof).flatten(-2, -1)
    angles_1dof: Tensor = body_pose[..., idx_1dof]
    cont_1dof: Tensor = torch.stack((angles_1dof.sin(), angles_1dof.cos()), dim=-1).flatten(-2, -1)
    trans: Tensor = body_pose[..., idx_trans]
    return torch.cat((cont_3dof, cont_1dof, trans), dim=-1)


def body_pose_continuous_to_params(body_pose_cont: Float32[Tensor, "*batch 260"]) -> Float32[Tensor, "*batch 133"]:
    """Map continuous 260D body pose back to 133D MHR body pose parameters (matches ``CompactPose('body')``)."""
    device: torch.device = body_pose_cont.device
    n_3dof_cont: int = 2 * len(_FLAT_3DOF_INDICES)  # 138
    n_1dof_cont: int = 2 * len(BODY_1DOF_INDICES)  # 116
    cont_3dof: Tensor = body_pose_cont[..., :n_3dof_cont].unflatten(-1, (-1, 6))
    params_3dof: Tensor = _rot6d_to_xyz_euler(cont_3dof).flatten(-2, -1)
    pairs_1dof: Tensor = body_pose_cont[..., n_3dof_cont : n_3dof_cont + n_1dof_cont].unflatten(-1, (-1, 2))
    params_1dof: Tensor = torch.atan2(pairs_1dof[..., 0], pairs_1dof[..., 1])
    params_trans: Tensor = body_pose_cont[..., n_3dof_cont + n_1dof_cont :]
    restore: Int64[Tensor, "133"] = torch.tensor(_RESTORE_ORDER, dtype=torch.long, device=device)
    return torch.cat((params_3dof, params_1dof, params_trans), dim=-1)[..., restore]


def _lower_body_cont_mask(device: torch.device) -> Float32[Tensor, "260"]:
    """Binary gradient mask (0 on lower-body DOFs, 1 on upper-body/spine DOFs) in 260D continuous space."""
    lower_set: set[int] = set(BODY_LOWER_BODY_INDICES)
    mask: list[float] = []
    for triple in BODY_3DOF_TRIPLES:
        keep: float = 0.0 if any(idx in lower_set for idx in triple) else 1.0
        mask.extend([keep] * 6)
    for idx in BODY_1DOF_INDICES:
        keep = 0.0 if idx in lower_set else 1.0
        mask.extend([keep, keep])
    for idx in BODY_TRANS_INDICES:
        mask.append(0.0 if idx in lower_set else 1.0)
    return torch.tensor(mask, dtype=torch.float32, device=device)


def _quaternion_mean(rotations: Float32[ndarray, "k 3 3"]) -> Float32[ndarray, "3 3"]:
    """Sign-invariant Markley (2007) quaternion average for ``k`` 3x3 rotation matrices."""
    if rotations.shape[0] == 1:
        return rotations[0].astype(np.float32)
    quats: ndarray = Rotation.from_matrix(rotations.astype(np.float64)).as_quat()  # (k, 4)
    scatter: ndarray = quats.T @ quats
    eigvals, eigvecs = np.linalg.eigh(scatter)
    best_q: ndarray = eigvecs[:, int(np.argmax(eigvals))]
    return Rotation.from_quat(best_q).as_matrix().astype(np.float32)


def _average_body_pose(body_poses: Float32[ndarray, "k 133"]) -> Float32[ndarray, "133"]:
    """Average ``k`` MHR body poses with sign-invariant quaternion means (3-DoF) and circular means (1-DoF)."""
    if body_poses.shape[0] == 1:
        return body_poses[0].astype(np.float32)
    out: Float32[ndarray, "133"] = np.zeros(133, dtype=np.float32)
    for triple in BODY_3DOF_TRIPLES:
        mats: Float32[ndarray, "k 3 3"] = Rotation.from_euler("xyz", body_poses[:, list(triple)].astype(np.float64)).as_matrix().astype(np.float32)
        mean_mat: Float32[ndarray, "3 3"] = _quaternion_mean(mats)
        out[list(triple)] = Rotation.from_matrix(mean_mat.astype(np.float64)).as_euler("xyz").astype(np.float32)
    idx_1dof: list[int] = list(BODY_1DOF_INDICES)
    angles: ndarray = body_poses[:, idx_1dof].astype(np.float64)
    out[idx_1dof] = np.arctan2(np.mean(np.sin(angles), axis=0), np.mean(np.cos(angles), axis=0)).astype(np.float32)
    idx_trans: list[int] = list(BODY_TRANS_INDICES)
    out[idx_trans] = np.mean(body_poses[:, idx_trans], axis=0).astype(np.float32)
    return out


@dataclass(slots=True)
class SequenceObservations:
    """Stacked per-view SAM 3D Body predictions over a synchronized multi-camera sequence."""

    keypoints_2d: Float32[ndarray, "n_views n_frames 70 2"]
    """Per-view SAM 3D Body 2D MHR-70 keypoints in pixels."""
    keypoints_3d_cam: Float32[ndarray, "n_views n_frames 70 3"]
    """Per-view camera-space 3D MHR-70 keypoints in metres (including ``pred_cam_t``)."""
    global_rot: Float32[ndarray, "n_views n_frames 3"]
    """Per-view camera-space MHR root rotation (XYZ Euler, radians)."""
    body_pose: Float32[ndarray, "n_views n_frames 133"]
    """Per-view 133D MHR body pose parameters."""
    hand_pose: Float32[ndarray, "n_views n_frames 108"]
    """Per-view 108D MHR hand pose PCA parameters."""
    scale: Float32[ndarray, "n_views n_frames 28"]
    """Per-view 28D MHR scale PCA parameters."""
    shape: Float32[ndarray, "n_views n_frames 45"]
    """Per-view 45D MHR shape PCA parameters."""
    translation_cam: Float32[ndarray, "n_views n_frames 3"]
    """Per-view camera-space MHR translation ``pred_cam_t`` in metres."""
    valid: Bool[ndarray, "n_views n_frames"]
    """True where view ``v`` produced a person prediction at frame ``t``."""
    weights: Float32[ndarray, "n_views n_frames 70"]
    """Per-observation occlusion and boundary weights ``w_ctk``."""


@dataclass(slots=True)
class SequenceOptimizerConfig:
    """Hyperparameters for whole-sequence FORM-HOI-style multiview MHR fitting."""

    num_iterations: int = 120
    """Total Adam optimization steps over the full sequence."""
    learning_rate: float = 0.02
    """Initial Adam learning rate."""
    final_learning_rate: float = 0.002
    """Final learning rate reached by exponential decay during the second half of optimization."""
    chunk_size: int = 64
    """Frame chunk size for memory-bounded gradient accumulation (FORM-HOI Sec. 4.1)."""
    geman_mcclure_sigma_px: float = 15.0
    """Geman-McClure robust scale parameter in pixels."""
    lambda_temp: float = 2.0
    """First-order temporal smoothness weight (FORM-HOI Sec. 4.1)."""
    lambda_accel: float = 0.5
    """Second-order acceleration smoothness weight on continuous sequence state."""
    lambda_shape_prior: float = 0.01
    """L2 regularization keeping shared shape and scale near the initialization median."""
    lambda_hand_prior: float = 0.005
    """L2 regularization keeping unobserved hand PCA coefficients anatomical."""
    lambda_pose_prior: float = 0.001
    """Mild L2 regularization keeping unobserved body joints near the initialized pose."""
    anatomical_group_weights: tuple[float, float, float, float, float] = (1.0, 1.0, 1.0, 1.0, 1.0)
    """Aggregate weights for ``(face, body, feet, hands, auxiliary)`` MHR-70 groups."""
    disagreement_threshold_m: float = 0.12
    """Median world-space 3D keypoint discrepancy triggering best-view fallback during initialization."""
    hysteresis_frames: int = 10
    """Consecutive frames another view must agree clearly better before switching fallback view (FORM-HOI Sec. 4.1)."""
    hysteresis_margin_m: float = 0.02
    """Minimum agreement margin in metres to count as clearly better for hysteresis switching."""
    root_pivot_m: tuple[float, float, float] = MHR_ROOT_PIVOT_M
    """MHR joint-1 root pivot in local metres."""
    freeze_lower_body: bool = False
    """When True, freezes hip-to-foot DOFs at their initialized pose (useful when a table hides the legs)."""
    grad_clip_norm: float = 10.0
    """Gradient clipping norm across all optimized parameters."""


@dataclass(slots=True)
class SequenceInit:
    """World-frame initialization for whole-sequence MHR optimization."""

    world_rot_6d: Float32[ndarray, "n_frames 6"]
    """Initial continuous 6D world root rotations."""
    world_trans: Float32[ndarray, "n_frames 3"]
    """Initial world pelvis pivot positions in metres."""
    body_pose_cont: Float32[ndarray, "n_frames 260"]
    """Initial continuous 260D body poses."""
    hand_pose: Float32[ndarray, "n_frames 108"]
    """Initial 108D hand PCA poses."""
    shape: Float32[ndarray, "45"]
    """Shared initial MHR identity shape."""
    scale: Float32[ndarray, "28"]
    """Shared initial MHR scale."""
    selected_view: Int64[ndarray, "n_frames"]
    """``-1`` where views were averaged; ``>= 0`` giving the fallback view index on disagreement frames."""


@dataclass(slots=True)
class SequenceOptimizationResult:
    """Whole-sequence fused MHR parameters and world-space 3D keypoints."""

    world_rot_mat: Float32[ndarray, "n_frames 3 3"]
    """Optimized world-space root rotation matrices."""
    world_trans: Float32[ndarray, "n_frames 3"]
    """Optimized world-space pelvis pivot positions in metres."""
    body_pose: Float32[ndarray, "n_frames 133"]
    """Optimized 133D MHR body pose parameters."""
    hand_pose: Float32[ndarray, "n_frames 108"]
    """Optimized 108D MHR hand pose PCA parameters."""
    shape: Float32[ndarray, "45"]
    """Shared sequence-wide 45D MHR identity shape."""
    scale: Float32[ndarray, "28"]
    """Shared sequence-wide 28D MHR scale."""
    keypoints_3d_world: Float32[ndarray, "n_frames 70 3"]
    """Fused MHR-70 3D keypoints in world coordinates (metres)."""
    loss_history: list[float]
    """Total objective value recorded at each optimization iteration."""
    selected_init_view: Int64[ndarray, "n_frames"]
    """Per-frame initialization provenance (``-1`` = averaged, ``>= 0`` = fallback view)."""


def initialize_sequence_world(
    obs: SequenceObservations,
    world_T_cams: Float[ndarray, "n_views 4 4"],
    config: SequenceOptimizerConfig | None = None,
) -> SequenceInit:
    """Transform per-view MHR predictions to world space and average with disagreement fallback.

    Follows FORM-HOI Sec. 4.1: sign-invariant quaternion averaging for 3-DoF rotations, circular averaging
    for 1-DoF angles, arithmetic mean for other parameters, best-agreeing-view fallback on disagreement frames,
    and 10-frame hysteresis before switching fallback view.

    Args:
        obs: Stacked per-view SAM 3D Body predictions.
        world_T_cams: Camera-to-world transforms ``[n_views, 4, 4]``.
        config: Sequence optimizer configuration (uses defaults when None).

    Returns:
        World-space initial sequence parameters.

    Raises:
        ValueError: If no valid person detection exists in any view or frame.
    """
    cfg: SequenceOptimizerConfig = config or SequenceOptimizerConfig()
    n_views: int = int(obs.valid.shape[0])
    n_frames: int = int(obs.valid.shape[1])
    if not obs.valid.any():
        raise ValueError("Cannot initialize sequence: no valid detections in any view or frame.")

    flip: Float32[ndarray, "3 3"] = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    pivot: Float32[ndarray, "3"] = np.asarray(cfg.root_pivot_m, dtype=np.float32)
    flip_pivot: Float32[ndarray, "3"] = flip @ pivot

    # Transform every valid view-frame prediction into world coordinates.
    per_view_R_world: Float32[ndarray, "n_views n_frames 3 3"] = np.broadcast_to(
        np.eye(3, dtype=np.float32), (n_views, n_frames, 3, 3)
    ).copy()
    per_view_p_world: Float32[ndarray, "n_views n_frames 3"] = np.zeros((n_views, n_frames, 3), dtype=np.float32)
    per_view_kpts_world: Float32[ndarray, "n_views n_frames 70 3"] = np.full((n_views, n_frames, 70, 3), np.nan, dtype=np.float32)

    for v in range(n_views):
        w_R_c: Float32[ndarray, "3 3"] = world_T_cams[v, :3, :3].astype(np.float32)
        w_t_c: Float32[ndarray, "3"] = world_T_cams[v, :3, 3].astype(np.float32)
        w_R_mhr: Float32[ndarray, "3 3"] = w_R_c @ flip
        valid_frames: Int64[ndarray, "m"] = np.flatnonzero(obs.valid[v])
        if valid_frames.size == 0:
            continue
        r_mhr: Float32[ndarray, "m 3 3"] = Rotation.from_euler(
            "xyz", obs.global_rot[v, valid_frames].astype(np.float64)
        ).as_matrix().astype(np.float32)
        per_view_R_world[v, valid_frames] = np.einsum("ij,mjk->mik", w_R_mhr, r_mhr)
        per_view_p_world[v, valid_frames] = np.einsum("ij,mj->mi", w_R_c, obs.translation_cam[v, valid_frames] + flip_pivot[None]) + w_t_c[None]
        per_view_kpts_world[v, valid_frames] = np.einsum("ij,mkj->mki", w_R_c, obs.keypoints_3d_cam[v, valid_frames]) + w_t_c[None, None]

    world_R: Float32[ndarray, "n_frames 3 3"] = np.broadcast_to(np.eye(3, dtype=np.float32), (n_frames, 3, 3)).copy()
    world_p: Float32[ndarray, "n_frames 3"] = np.zeros((n_frames, 3), dtype=np.float32)
    body_pose_init: Float32[ndarray, "n_frames 133"] = np.zeros((n_frames, 133), dtype=np.float32)
    hand_pose_init: Float32[ndarray, "n_frames 108"] = np.zeros((n_frames, 108), dtype=np.float32)
    selected_view: Int64[ndarray, "n_frames"] = np.full(n_frames, -1, dtype=np.int64)
    has_frame: Bool[ndarray, "n_frames"] = np.zeros(n_frames, dtype=bool)

    active_fallback: int | None = None
    challenger_view: int | None = None
    challenger_streak: int = 0

    for t in range(n_frames):
        valid_views: Int64[ndarray, "k"] = np.flatnonzero(obs.valid[:, t])
        if valid_views.size == 0:
            continue
        has_frame[t] = True
        if valid_views.size == 1:
            v0: int = int(valid_views[0])
            world_R[t] = per_view_R_world[v0, t]
            world_p[t] = per_view_p_world[v0, t]
            body_pose_init[t] = obs.body_pose[v0, t]
            hand_pose_init[t] = obs.hand_pose[v0, t]
            selected_view[t] = v0
            continue

        # Measure cross-view agreement in world 3D keypoint space.
        kpts_vt: Float32[ndarray, "k 70 3"] = per_view_kpts_world[valid_views, t]
        mean_kpts: Float32[ndarray, "70 3"] = np.mean(kpts_vt, axis=0)
        dev_from_mean: Float32[ndarray, "k"] = np.median(np.linalg.norm(kpts_vt - mean_kpts[None], axis=-1), axis=-1).astype(np.float32)
        disagree: bool = float(np.max(dev_from_mean)) > float(cfg.disagreement_threshold_m)

        if not disagree:
            world_R[t] = _quaternion_mean(per_view_R_world[valid_views, t])
            world_p[t] = np.mean(per_view_p_world[valid_views, t], axis=0)
            body_pose_init[t] = _average_body_pose(obs.body_pose[valid_views, t])
            hand_pose_init[t] = np.mean(obs.hand_pose[valid_views, t], axis=0)
            selected_view[t] = -1
            challenger_view = None
            challenger_streak = 0
            continue

        # Score each valid view by its median agreement with all other valid views.
        k_cnt: int = int(valid_views.size)
        pair_dists: Float32[ndarray, "k k"] = np.zeros((k_cnt, k_cnt), dtype=np.float32)
        for i in range(k_cnt):
            for j in range(i + 1, k_cnt):
                d_ij: float = float(np.median(np.linalg.norm(kpts_vt[i] - kpts_vt[j], axis=-1)))
                pair_dists[i, j] = d_ij
                pair_dists[j, i] = d_ij
        view_scores: dict[int, float] = {}
        for i, v_idx in enumerate(valid_views.tolist()):
            others: list[float] = [float(pair_dists[i, j]) for j in range(k_cnt) if j != i]
            view_scores[int(v_idx)] = float(np.median(others))
        best_v: int = min(view_scores, key=lambda v_id: view_scores[v_id])

        if active_fallback is None or active_fallback not in view_scores:
            active_fallback = best_v
            challenger_view = None
            challenger_streak = 0
        elif best_v != active_fallback and view_scores[best_v] + float(cfg.hysteresis_margin_m) < view_scores[active_fallback]:
            if challenger_view == best_v:
                challenger_streak += 1
            else:
                challenger_view = best_v
                challenger_streak = 1
            if challenger_streak >= cfg.hysteresis_frames:
                active_fallback = best_v
                challenger_view = None
                challenger_streak = 0
        else:
            challenger_view = None
            challenger_streak = 0

        chosen: int = active_fallback
        world_R[t] = per_view_R_world[chosen, t]
        world_p[t] = per_view_p_world[chosen, t]
        body_pose_init[t] = obs.body_pose[chosen, t]
        hand_pose_init[t] = obs.hand_pose[chosen, t]
        selected_view[t] = chosen

    # Interpolate any frame with zero valid detections.
    if not has_frame.all():
        good_t: Int64[ndarray, "g"] = np.flatnonzero(has_frame)
        all_t: Int64[ndarray, "n_frames"] = np.arange(n_frames, dtype=np.int64)
        for axis in range(3):
            world_p[:, axis] = np.interp(all_t, good_t, world_p[good_t, axis]).astype(np.float32)
        for col in range(133):
            body_pose_init[:, col] = np.interp(all_t, good_t, body_pose_init[good_t, col]).astype(np.float32)
        for col in range(108):
            hand_pose_init[:, col] = np.interp(all_t, good_t, hand_pose_init[good_t, col]).astype(np.float32)
        if good_t.size == 1:
            world_R[:] = world_R[good_t[0]]
        else:
            clamped_t: Int64[ndarray, "n_frames"] = np.clip(all_t, int(good_t[0]), int(good_t[-1]))
            slerp = Slerp(good_t.astype(np.float64), Rotation.from_matrix(world_R[good_t].astype(np.float64)))
            world_R[:] = slerp(clamped_t.astype(np.float64)).as_matrix().astype(np.float32)

    # Sequence-wide shared shape & scale initialized from the robust median over all valid view-frames.
    valid_flat_v, valid_flat_t = np.nonzero(obs.valid)
    shared_shape: Float32[ndarray, "45"] = np.median(obs.shape[valid_flat_v, valid_flat_t], axis=0).astype(np.float32)
    shared_scale: Float32[ndarray, "28"] = np.median(obs.scale[valid_flat_v, valid_flat_t], axis=0).astype(np.float32)

    world_rot_6d: Float32[ndarray, "n_frames 6"] = rotmat_to_rot6d(torch.from_numpy(world_R)).numpy().astype(np.float32)
    body_pose_cont: Float32[ndarray, "n_frames 260"] = body_pose_params_to_continuous(
        torch.from_numpy(body_pose_init)
    ).numpy().astype(np.float32)

    return SequenceInit(
        world_rot_6d=world_rot_6d,
        world_trans=world_p,
        body_pose_cont=body_pose_cont,
        hand_pose=hand_pose_init,
        shape=shared_shape,
        scale=shared_scale,
        selected_view=selected_view,
    )


class MultiviewSequenceOptimizer:
    """Whole-sequence FORM-HOI-style multiview MHR optimizer in world coordinates."""

    def __init__(
        self,
        projection_matrices: Float[ndarray, "n_views 3 4"],
        world_T_cams: Float[ndarray, "n_views 4 4"],
        mhr_head: MhrBodyModel,
        config: SequenceOptimizerConfig | None = None,
        device: str = "cuda",
    ) -> None:
        self.config: SequenceOptimizerConfig = config or SequenceOptimizerConfig()
        self.device: torch.device = torch.device(device)
        self.n_views: int = int(projection_matrices.shape[0])
        self.world_T_cams: Float32[ndarray, "n_views 4 4"] = world_T_cams.astype(np.float32)
        self.P: Float32[Tensor, "n_views 3 4"] = torch.from_numpy(projection_matrices.astype(np.float32)).to(self.device)
        self.mhr_head: MhrBodyModel = mhr_head
        self.pivot: Float32[Tensor, "3"] = torch.tensor(self.config.root_pivot_m, dtype=torch.float32, device=self.device)
        self._supports_keypoints_only: bool = "keypoints_only" in inspect.signature(mhr_head.mhr_forward).parameters

        anatomical: Float32[Tensor, "70"] = mhr70_anatomical_weights(self.config.anatomical_group_weights, device=self.device)
        self.reproj_loss = GemanMcClureReprojectionLoss(
            sigma_px=self.config.geman_mcclure_sigma_px,
            anatomical_weights=anatomical,
        )
        self.temporal_loss = SequenceTemporalLoss()
        self.accel_loss = SequenceAccelerationLoss()

    def _mhr_keypoints_world(
        self,
        world_rot_6d: Float32[Tensor, "b 6"],
        world_trans: Float32[Tensor, "b 3"],
        body_pose_cont: Float32[Tensor, "b 260"],
        hand_pose: Float32[Tensor, "b 108"],
        shape: Float32[Tensor, "45"],
        scale: Float32[Tensor, "28"],
    ) -> Float32[Tensor, "b 70 3"]:
        batch: int = int(world_rot_6d.shape[0])
        zeros: Float32[Tensor, "b 3"] = torch.zeros((batch, 3), dtype=torch.float32, device=self.device)
        body_params: Float32[Tensor, "b 133"] = body_pose_continuous_to_params(body_pose_cont)
        shape_batch: Float32[Tensor, "b 45"] = shape[None].expand(batch, -1)
        scale_batch: Float32[Tensor, "b 28"] = scale[None].expand(batch, -1)
        if self._supports_keypoints_only:
            raw = self.mhr_head.mhr_forward(
                global_trans=zeros,
                global_rot=zeros,
                body_pose_params=body_params,
                hand_pose_params=hand_pose,
                scale_params=scale_batch,
                shape_params=shape_batch,
                expr_params=None,
                return_keypoints=True,
                keypoints_only=True,  # type: ignore[call-arg]
            )
        else:
            raw = self.mhr_head.mhr_forward(
                global_trans=zeros,
                global_rot=zeros,
                body_pose_params=body_params,
                hand_pose_params=hand_pose,
                scale_params=scale_batch,
                shape_params=shape_batch,
                expr_params=None,
                return_keypoints=True,
            )
        mhr_tuple: tuple[Tensor, ...] = expect_mhr_tensor_tuple(raw, min_len=2)
        kpts_local: Float32[Tensor, "b 70 3"] = mhr_tuple[1][:, :70, :]
        rot_world: Float32[Tensor, "b 3 3"] = rot6d_to_rotmat(world_rot_6d)
        return torch.einsum("bij,bkj->bki", rot_world, kpts_local - self.pivot[None, None, :]) + world_trans[:, None, :]

    def _project_world(self, kpts_world: Float32[Tensor, "b 70 3"]) -> Float32[Tensor, "n_views b 70 2"]:
        ones: Float32[Tensor, "b 70 1"] = torch.ones((kpts_world.shape[0], kpts_world.shape[1], 1), dtype=kpts_world.dtype, device=self.device)
        hom: Float32[Tensor, "b 70 4"] = torch.cat((kpts_world, ones), dim=-1)
        uv_h: Float32[Tensor, "n_views b 70 3"] = torch.einsum("vij,bkj->vbki", self.P, hom)
        z: Float32[Tensor, "n_views b 70 1"] = uv_h[..., 2:3]
        z_safe: Float32[Tensor, "n_views b 70 1"] = torch.where(z.abs() < 1e-6, torch.sign(z).clamp(min=1.0) * 1e-6, z)
        return uv_h[..., :2] / z_safe

    def optimize(
        self,
        obs: SequenceObservations,
        init: SequenceInit | None = None,
        *,
        log_interval: int = 0,
    ) -> SequenceOptimizationResult:
        """Jointly optimize shared shape/scale and per-frame world pose + hands over the sequence.

        Args:
            obs: Multi-view SAM 3D Body observations and occlusion weights ``w_ctk``.
            init: Optional precomputed world-frame initialization; computed automatically if None.
            log_interval: If positive, print iteration loss every ``log_interval`` steps.

        Returns:
            Optimized sequence parameters, world 3D keypoints, and loss history.
        """
        cfg: SequenceOptimizerConfig = self.config
        seq_init: SequenceInit = init if init is not None else initialize_sequence_world(obs, self.world_T_cams, cfg)
        n_frames: int = int(obs.keypoints_2d.shape[1])

        world_rot_6d: torch.nn.Parameter = torch.nn.Parameter(torch.from_numpy(seq_init.world_rot_6d).to(self.device))
        world_trans: torch.nn.Parameter = torch.nn.Parameter(torch.from_numpy(seq_init.world_trans).to(self.device))
        body_pose_cont: torch.nn.Parameter = torch.nn.Parameter(torch.from_numpy(seq_init.body_pose_cont).to(self.device))
        hand_pose: torch.nn.Parameter = torch.nn.Parameter(torch.from_numpy(seq_init.hand_pose).to(self.device))
        shape: torch.nn.Parameter = torch.nn.Parameter(torch.from_numpy(seq_init.shape).to(self.device))
        scale: torch.nn.Parameter = torch.nn.Parameter(torch.from_numpy(seq_init.scale).to(self.device))

        shape_ref: Float32[Tensor, "45"] = shape.detach().clone()
        scale_ref: Float32[Tensor, "28"] = scale.detach().clone()
        body_ref: Float32[Tensor, "n_frames 260"] = body_pose_cont.detach().clone()
        lower_mask: Float32[Tensor, "1 260"] | None = _lower_body_cont_mask(self.device)[None] if cfg.freeze_lower_body else None

        target_2d: Float32[Tensor, "n_views n_frames 70 2"] = torch.from_numpy(
            np.nan_to_num(obs.keypoints_2d, nan=0.0).astype(np.float32)
        ).to(self.device)
        weights_2d: Float32[Tensor, "n_views n_frames 70"] = torch.from_numpy(obs.weights.astype(np.float32)).to(self.device)

        params: list[torch.nn.Parameter] = [world_rot_6d, world_trans, body_pose_cont, hand_pose, shape, scale]
        optimizer = torch.optim.Adam(params, lr=cfg.learning_rate)

        chunk_size: int = max(1, int(cfg.chunk_size))
        num_chunks: int = int(math.ceil(n_frames / chunk_size))
        loss_history: list[float] = []

        for iteration in range(cfg.num_iterations):
            if iteration >= cfg.num_iterations // 2 and cfg.num_iterations > 1:
                frac: float = (iteration - cfg.num_iterations // 2) / max(1, cfg.num_iterations - 1 - cfg.num_iterations // 2)
                lr: float = cfg.learning_rate * (cfg.final_learning_rate / cfg.learning_rate) ** frac
                for group in optimizer.param_groups:
                    group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)

            # Accumulate exact full-sequence reprojection gradients across 64-frame chunks.
            reproj_total_val: float = 0.0
            for start in range(0, n_frames, chunk_size):
                stop: int = min(n_frames, start + chunk_size)
                kpts_chunk: Float32[Tensor, "b 70 3"] = self._mhr_keypoints_world(
                    world_rot_6d[start:stop],
                    world_trans[start:stop],
                    body_pose_cont[start:stop],
                    hand_pose[start:stop],
                    shape,
                    scale,
                )
                proj_chunk: Float32[Tensor, "n_views b 70 2"] = self._project_world(kpts_chunk)
                chunk_loss: Tensor = self.reproj_loss(
                    proj_chunk,
                    target_2d[:, start:stop],
                    weights_2d[:, start:stop],
                ) / float(num_chunks)
                chunk_loss.backward()
                reproj_total_val += float(chunk_loss.detach().item())

            # Full-sequence temporal smoothness + regularizers.
            state_z: Float32[Tensor, "n_frames 377"] = torch.cat((world_trans, world_rot_6d, body_pose_cont, hand_pose), dim=-1)
            reg_loss: Tensor = cfg.lambda_temp * self.temporal_loss(state_z)
            if cfg.lambda_accel > 0.0:
                reg_loss = reg_loss + cfg.lambda_accel * self.accel_loss(state_z)
            if cfg.lambda_shape_prior > 0.0:
                reg_loss = reg_loss + cfg.lambda_shape_prior * ((shape - shape_ref).square().mean() + (scale - scale_ref).square().mean())
            if cfg.lambda_hand_prior > 0.0:
                reg_loss = reg_loss + cfg.lambda_hand_prior * hand_pose.square().mean()
            if cfg.lambda_pose_prior > 0.0:
                reg_loss = reg_loss + cfg.lambda_pose_prior * (body_pose_cont - body_ref).square().mean()
            reg_loss.backward()

            if lower_mask is not None and body_pose_cont.grad is not None:
                body_pose_cont.grad.mul_(lower_mask)
            if cfg.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip_norm)
            optimizer.step()

            total_val: float = reproj_total_val + float(reg_loss.detach().item())
            loss_history.append(total_val)
            if log_interval > 0 and (iteration == 0 or (iteration + 1) % log_interval == 0 or iteration == cfg.num_iterations - 1):
                print(
                    f"  [seq-opt] iter={iteration + 1}/{cfg.num_iterations} total={total_val:.5f} "
                    f"reproj={reproj_total_val:.5f} reg={float(reg_loss.detach().item()):.5f}",
                    flush=True,
                )

        with torch.no_grad():
            final_kpts: list[Float32[ndarray, "b 70 3"]] = []
            for start in range(0, n_frames, chunk_size):
                stop = min(n_frames, start + chunk_size)
                kpts_chunk = self._mhr_keypoints_world(
                    world_rot_6d[start:stop],
                    world_trans[start:stop],
                    body_pose_cont[start:stop],
                    hand_pose[start:stop],
                    shape,
                    scale,
                )
                final_kpts.append(kpts_chunk.cpu().numpy())
            world_rot_mat_np: Float32[ndarray, "n_frames 3 3"] = rot6d_to_rotmat(world_rot_6d).cpu().numpy().astype(np.float32)
            body_pose_np: Float32[ndarray, "n_frames 133"] = body_pose_continuous_to_params(body_pose_cont).cpu().numpy().astype(np.float32)

        return SequenceOptimizationResult(
            world_rot_mat=world_rot_mat_np,
            world_trans=world_trans.detach().cpu().numpy().astype(np.float32),
            body_pose=body_pose_np,
            hand_pose=hand_pose.detach().cpu().numpy().astype(np.float32),
            shape=shape.detach().cpu().numpy().astype(np.float32),
            scale=scale.detach().cpu().numpy().astype(np.float32),
            keypoints_3d_world=np.concatenate(final_kpts, axis=0).astype(np.float32),
            loss_history=loss_history,
            selected_init_view=seq_init.selected_view,
        )


def evaluate_sequence_meshes(
    result: SequenceOptimizationResult,
    mhr_head: MhrBodyModel,
    *,
    device: str = "cuda",
    chunk_size: int = 64,
    root_pivot_m: tuple[float, float, float] = MHR_ROOT_PIVOT_M,
) -> Float32[ndarray, "n_frames n_verts 3"]:
    """Evaluate full world-space MHR mesh vertices once after sequence optimization.

    Args:
        result: Optimized sequence parameters.
        mhr_head: Differentiable MHR head producing vertices.
        device: Torch device for forward kinematics.
        chunk_size: Frames evaluated per batch.
        root_pivot_m: MHR joint-1 root pivot in local metres.

    Returns:
        World-space mesh vertices ``[n_frames, n_verts, 3]``.
    """
    torch_device: torch.device = torch.device(device)
    n_frames: int = int(result.world_trans.shape[0])
    pivot: Float32[Tensor, "3"] = torch.tensor(root_pivot_m, dtype=torch.float32, device=torch_device)
    shape_t: Float32[Tensor, "45"] = torch.from_numpy(result.shape).to(torch_device)
    scale_t: Float32[Tensor, "28"] = torch.from_numpy(result.scale).to(torch_device)
    chunks: list[Float32[ndarray, "b n_verts 3"]] = []
    with torch.no_grad():
        for start in range(0, n_frames, chunk_size):
            stop: int = min(n_frames, start + chunk_size)
            batch: int = stop - start
            zeros: Float32[Tensor, "b 3"] = torch.zeros((batch, 3), dtype=torch.float32, device=torch_device)
            body_t: Float32[Tensor, "b 133"] = torch.from_numpy(result.body_pose[start:stop]).to(torch_device)
            hand_t: Float32[Tensor, "b 108"] = torch.from_numpy(result.hand_pose[start:stop]).to(torch_device)
            verts_local: Float32[Tensor, "b n_verts 3"] = expect_mhr_vertices(
                mhr_head.mhr_forward(
                    global_trans=zeros,
                    global_rot=zeros,
                    body_pose_params=body_t,
                    hand_pose_params=hand_t,
                    scale_params=scale_t[None].expand(batch, -1),
                    shape_params=shape_t[None].expand(batch, -1),
                    expr_params=None,
                    return_keypoints=False,
                )
            )
            rot_t: Float32[Tensor, "b 3 3"] = torch.from_numpy(result.world_rot_mat[start:stop]).to(torch_device)
            trans_t: Float32[Tensor, "b 3"] = torch.from_numpy(result.world_trans[start:stop]).to(torch_device)
            verts_world: Float32[Tensor, "b n_verts 3"] = (
                torch.einsum("bij,bvj->bvi", rot_t, verts_local - pivot[None, None, :]) + trans_t[:, None, :]
            )
            chunks.append(verts_world.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


__all__ = [
    "BODY_3DOF_TRIPLES",
    "BODY_1DOF_INDICES",
    "BODY_TRANS_INDICES",
    "BODY_LOWER_BODY_INDICES",
    "MHR_ROOT_PIVOT_M",
    "rotmat_to_rot6d",
    "rot6d_to_rotmat",
    "body_pose_params_to_continuous",
    "body_pose_continuous_to_params",
    "SequenceObservations",
    "SequenceOptimizerConfig",
    "SequenceInit",
    "SequenceOptimizationResult",
    "initialize_sequence_world",
    "MultiviewSequenceOptimizer",
    "evaluate_sequence_meshes",
]
