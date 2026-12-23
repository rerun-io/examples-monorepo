"""Neon-owned evaluation metrics for LoopMap and Memor 60 FPS project.

Computes camera pose accuracy (Sim3 ATE RMSE, RPE trans/rot, pairwise rotation &
translation AUC@5/15 deg) and depth accuracy (global-scale & median-scale AbsRel,
delta1). Astra may NEVER edit this file; its SHA256 is recorded in STATUS.md.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from simplecv.ops.umeyama import SimilarityTransform, umeyama_alignment


@dataclass(frozen=True, slots=True)
class PoseMetrics:
    """Pose accuracy metrics comparing predicted vs ground-truth c2w poses."""

    ate_sim3_m: float
    sim3_scale: float
    rpe_trans_m: float
    rpe_rot_deg: float
    rot_auc_5: float
    rot_auc_15: float
    trans_auc_5: float
    trans_auc_15: float
    num_frames: int
    num_pairs_rot: int
    num_pairs_trans: int


@dataclass(frozen=True, slots=True)
class DepthMetrics:
    """Depth accuracy metrics comparing predicted vs GT depth maps."""

    abs_rel_global_scale: float
    delta1_global_scale: float
    abs_rel_seq_median: float
    delta1_seq_median: float
    seq_median_scale: float
    valid_pixels: int


@dataclass(frozen=True, slots=True)
class ClipEvalMetrics:
    """Combined per-clip evaluation metrics."""

    clip_name: str
    pose: PoseMetrics
    depth: DepthMetrics | None

    def to_dict(self) -> dict[str, object]:
        return {
            "clip_name": self.clip_name,
            "pose": asdict(self.pose),
            "depth": None if self.depth is None else asdict(self.depth),
        }


def _rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Geodesic angle in degrees between batches of (..., 3, 3) rotation matrices."""
    rel = np.matmul(np.swapaxes(rot_a, -1, -2), rot_b)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_val = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


def _auc_at_threshold(errors_deg: np.ndarray, threshold_deg: float) -> float:
    """Compute standard normalized area under recall curve up to threshold_deg."""
    if errors_deg.size == 0:
        return 0.0
    sorted_err = np.sort(errors_deg.astype(np.float64))
    n = float(sorted_err.size)
    # Piecewise-constant recall step integration over [0, threshold_deg].
    in_range = sorted_err[sorted_err < threshold_deg]
    if in_range.size == 0:
        return 0.0
    xs = np.concatenate([[0.0], in_range, [threshold_deg]])
    ys = np.concatenate([[0.0], np.arange(1, in_range.size + 1, dtype=np.float64) / n, [in_range.size / n]])
    area = float(np.sum((xs[1:] - xs[:-1]) * ys[:-1]))
    return area / threshold_deg


def evaluate_poses(
    pred_c2w: np.ndarray,
    gt_c2w: np.ndarray,
    *,
    max_pairs: int = 1000,
    min_baseline_m: float = 0.05,
) -> PoseMetrics:
    """Evaluate predicted (N, 4, 4) camera-to-world poses against GT (N, 4, 4)."""
    pred = np.asarray(pred_c2w, dtype=np.float64)
    gt = np.asarray(gt_c2w, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[1:] != (4, 4):
        raise ValueError(f"Pose shape mismatch: pred={pred.shape}, gt={gt.shape}")
    if not np.isfinite(pred).all():
        raise ValueError("Predicted poses contain NaN/Inf")

    n = pred.shape[0]
    pred_t = pred[:, :3, 3]
    gt_t = gt[:, :3, 3]
    sim3: SimilarityTransform = umeyama_alignment(pred_t, gt_t, allow_scaling=True, degenerate="unit_scale")
    aligned_t = sim3.apply(pred_t)
    ate_sim3_m = float(np.sqrt(np.mean(np.sum((aligned_t - gt_t) ** 2, axis=1))))

    # Align full SE(3) poses into GT frame for RPE
    aligned_r = np.matmul(sim3.dst_R_src[None, :, :], pred[:, :3, :3])
    # Frame-to-frame relative poses (delta = 1)
    pred_rel_r = np.matmul(np.swapaxes(aligned_r[:-1], -1, -2), aligned_r[1:])
    gt_rel_r = np.matmul(np.swapaxes(gt[:-1, :3, :3], -1, -2), gt[1:, :3, :3])
    rpe_rot_deg = float(np.sqrt(np.mean(_rotation_angle_deg(pred_rel_r, gt_rel_r) ** 2)))

    pred_rel_t = np.einsum("nij,nj->ni", np.swapaxes(aligned_r[:-1], -1, -2), aligned_t[1:] - aligned_t[:-1])
    gt_rel_t = np.einsum("nij,nj->ni", np.swapaxes(gt[:-1, :3, :3], -1, -2), gt_t[1:] - gt_t[:-1])
    rpe_trans_m = float(np.sqrt(np.mean(np.sum((pred_rel_t - gt_rel_t) ** 2, axis=1))))

    # Deterministic pair sampling for pairwise AUC
    all_i, all_j = np.triu_indices(n, k=1)
    num_all = all_i.size
    if num_all > max_pairs:
        idx = np.linspace(0, num_all - 1, max_pairs, dtype=np.int64)
        pi, pj = all_i[idx], all_j[idx]
    else:
        pi, pj = all_i, all_j

    p_rij = np.matmul(np.swapaxes(pred[pi, :3, :3], -1, -2), pred[pj, :3, :3])
    g_rij = np.matmul(np.swapaxes(gt[pi, :3, :3], -1, -2), gt[pj, :3, :3])
    rot_errs = _rotation_angle_deg(p_rij, g_rij)

    # Relative translation direction in source camera frame
    p_tij = np.einsum("nij,nj->ni", np.swapaxes(pred[pi, :3, :3], -1, -2), pred_t[pj] - pred_t[pi])
    g_tij = np.einsum("nij,nj->ni", np.swapaxes(gt[pi, :3, :3], -1, -2), gt_t[pj] - gt_t[pi])
    g_norm = np.linalg.norm(g_tij, axis=1)
    p_norm = np.linalg.norm(p_tij, axis=1)
    valid_base = (g_norm >= min_baseline_m) & (p_norm >= 1e-8)
    if np.any(valid_base):
        cos_t = np.sum((p_tij[valid_base] / p_norm[valid_base, None]) * (g_tij[valid_base] / g_norm[valid_base, None]), axis=1)
        trans_errs = np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0)))
    else:
        trans_errs = np.empty(0, dtype=np.float64)

    return PoseMetrics(
        ate_sim3_m=ate_sim3_m,
        sim3_scale=float(sim3.scale),
        rpe_trans_m=rpe_trans_m,
        rpe_rot_deg=rpe_rot_deg,
        rot_auc_5=_auc_at_threshold(rot_errs, 5.0),
        rot_auc_15=_auc_at_threshold(rot_errs, 15.0),
        trans_auc_5=_auc_at_threshold(trans_errs, 5.0),
        trans_auc_15=_auc_at_threshold(trans_errs, 15.0),
        num_frames=n,
        num_pairs_rot=int(rot_errs.size),
        num_pairs_trans=int(trans_errs.size),
    )


def evaluate_depths(
    pred_depths: np.ndarray,
    gt_depths: np.ndarray,
    *,
    global_scale: float,
    min_depth_m: float = 0.1,
    max_depth_m: float = 5.5,
) -> DepthMetrics:
    """Evaluate predicted (N, H_p, W_p) depth maps against GT (N, H_g, W_g) depth maps."""
    pred = np.asarray(pred_depths, dtype=np.float32)
    gt = np.asarray(gt_depths, dtype=np.float32)
    if pred.shape[0] != gt.shape[0]:
        raise ValueError(f"Depth frame count mismatch: pred={pred.shape[0]}, gt={gt.shape[0]}")
    if not np.isfinite(pred).all():
        raise ValueError("Predicted depths contain NaN/Inf")

    # Resize predicted depths to GT depth resolution via INTER_NEAREST to avoid edge smearing.
    n, hg, wg = gt.shape
    if pred.shape[1:] != (hg, wg):
        resized = np.empty((n, hg, wg), dtype=np.float32)
        for i in range(n):
            resized[i] = cv2.resize(pred[i], (wg, hg), interpolation=cv2.INTER_NEAREST)
        pred_eval = resized
    else:
        pred_eval = pred

    valid = np.isfinite(gt) & (gt > min_depth_m) & (gt < max_depth_m) & np.isfinite(pred_eval) & (pred_eval > 1e-6)
    p_v = pred_eval[valid].astype(np.float64)
    g_v = gt[valid].astype(np.float64)
    if p_v.size == 0:
        raise ValueError("No valid overlapping depth pixels found")

    # Sequence-level median scale alignment
    seq_scale = float(np.median(g_v / p_v))

    def _stats(scale: float) -> tuple[float, float]:
        scaled = p_v * scale
        abs_rel = float(np.mean(np.abs(scaled - g_v) / g_v))
        ratio = np.maximum(scaled / g_v, g_v / scaled)
        delta1 = float(np.mean(ratio < 1.25))
        return abs_rel, delta1

    abs_rel_g, d1_g = _stats(global_scale if math.isfinite(global_scale) and global_scale > 0 else seq_scale)
    abs_rel_m, d1_m = _stats(seq_scale)
    return DepthMetrics(
        abs_rel_global_scale=abs_rel_g,
        delta1_global_scale=d1_g,
        abs_rel_seq_median=abs_rel_m,
        delta1_seq_median=d1_m,
        seq_median_scale=seq_scale,
        valid_pixels=int(p_v.size),
    )
