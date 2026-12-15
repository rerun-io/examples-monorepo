"""Depth scores for dense reference maps and projected VIO landmarks."""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64
from PIL import Image
from serde import serde


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class DepthComparisonMetrics:
    """Dense depth scores. Empty selections have null errors and accuracies."""

    abs_rel: float | None
    """Mean absolute error divided by reference depth per pixel."""
    rmse_m: float | None
    """Root mean square error in metres."""
    delta_1_05: float | None
    """Fraction with symmetric depth ratio below 1.05."""
    delta_1_10: float | None
    """Fraction with symmetric depth ratio below 1.10."""
    delta_1_25: float | None
    """Fraction with symmetric depth ratio below 1.25."""
    valid_ratio: float
    """Fraction of all pixels included in the comparison."""
    n_valid: int
    """Number of valid pixel pairs."""


def compute_depth_metrics(
    pred_m: Float32[np.ndarray, "h w"],
    ref_m: Float32[np.ndarray, "h w"],
    min_depth_m: float = 0.2,
    max_depth_m: float = 10.0,
) -> DepthComparisonMetrics:
    """Score aligned depth images with the K1 dump evaluation mask.

    Args:
        pred_m: Float32[np.ndarray, "h w"] predicted depth in (0.1, 20) metres.
        ref_m: Float32[np.ndarray, "h w"] reference depth in metres.
        min_depth_m: Exclusive lower bound for reference pixels.
        max_depth_m: Exclusive upper bound for reference pixels.
    """
    if pred_m.shape != ref_m.shape or not 0 <= min_depth_m < max_depth_m:
        raise ValueError("Expected equal image shapes and increasing nonnegative depth bounds")
    valid: Bool[np.ndarray, "h w"] = (ref_m > min_depth_m) & (ref_m < max_depth_m) & (pred_m > 0.1) & (pred_m < 20.0)
    count: int = int(np.count_nonzero(valid))
    if count == 0:
        return DepthComparisonMetrics(None, None, None, None, None, 0.0, 0)
    pred: Float32[np.ndarray, "n"] = pred_m[valid]
    ref: Float32[np.ndarray, "n"] = ref_m[valid]
    error: Float32[np.ndarray, "n"] = np.abs(pred - ref)
    ratio: Float32[np.ndarray, "n"] = np.maximum(pred / ref, ref / pred)
    return DepthComparisonMetrics(
        abs_rel=float(np.mean(error / ref)),
        rmse_m=float(np.sqrt(np.mean(error**2))),
        delta_1_05=float(np.mean(ratio < 1.05)),
        delta_1_10=float(np.mean(ratio < 1.10)),
        delta_1_25=float(np.mean(ratio < 1.25)),
        valid_ratio=count / valid.size,
        n_valid=count,
    )


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class VioMetricSummary:
    """Sparse landmark scores before any scale correction."""

    n_points: int
    """Number of matched landmarks."""
    median_err_cm: float | None
    """Median absolute depth error in centimetres."""
    abs_rel: float | None
    """Mean absolute error relative to landmark depth."""
    median_scale: float | None
    """Median of landmark depth divided by predicted depth."""
    delta_1_25: float | None
    """Fraction with symmetric depth ratio below 1.25."""


def sample_vio_pairs(
    depth_m: Float32[np.ndarray, "h w"],
    u_px: Float64[np.ndarray, "n"],
    v_px: Float64[np.ndarray, "n"],
    z_vio_m: Float64[np.ndarray, "n"],
    patch_radius: int = 1,
) -> list[tuple[float, float]]:
    """Collect predicted and landmark depths for pooling across frames.

    Args:
        depth_m: Float32[np.ndarray, "h w"] predicted depth in metres.
        u_px: Float64[np.ndarray, "n"] landmark columns.
        v_px: Float64[np.ndarray, "n"] landmark rows.
        z_vio_m: Float64[np.ndarray, "n"] landmark depths in the left camera.
        patch_radius: Half-width in pixels. Only full patches contribute.
    """
    if patch_radius < 0:
        raise ValueError("Patch radius must be nonnegative")
    pairs: list[tuple[float, float]] = []
    for u, v, z in zip(u_px, v_px, z_vio_m, strict=True):
        if not (0.2 < z < 10.0 and np.isfinite(u) and np.isfinite(v)):
            continue
        x: int = round(float(u))
        y: int = round(float(v))
        if not (patch_radius <= x < depth_m.shape[1] - patch_radius and patch_radius <= y < depth_m.shape[0] - patch_radius):
            continue
        patch: Float32[np.ndarray, "side side"] = depth_m[y - patch_radius : y + patch_radius + 1, x - patch_radius : x + patch_radius + 1]
        valid: Float32[np.ndarray, "pixels"] = patch[(patch > 0.15) & (patch < 12.0)]
        if valid.size:
            pairs.append((float(np.median(valid)), float(z)))
    return pairs


def summarize_vio_pairs(pairs: list[tuple[float, float]]) -> VioMetricSummary:
    """Score matched (prediction, landmark) depth pairs with equal point weights."""
    if not pairs:
        return VioMetricSummary(0, None, None, None, None)
    samples: Float64[np.ndarray, "n 2"] = np.asarray(pairs, dtype=np.float64)
    pred: Float64[np.ndarray, "n"] = samples[:, 0]
    vio: Float64[np.ndarray, "n"] = samples[:, 1]
    error: Float64[np.ndarray, "n"] = np.abs(pred - vio)
    return VioMetricSummary(
        n_points=len(pairs),
        median_err_cm=float(np.median(error) * 100),
        abs_rel=float(np.mean(error / vio)),
        median_scale=float(np.median(vio / pred)),
        delta_1_25=float(np.mean(np.maximum(pred / vio, vio / pred) < 1.25)),
    )


def evaluate_against_vio(
    depth_m: Float32[np.ndarray, "h w"],
    u_px: Float64[np.ndarray, "n"],
    v_px: Float64[np.ndarray, "n"],
    z_vio_m: Float64[np.ndarray, "n"],
    patch_radius: int = 1,
) -> VioMetricSummary:
    """Compare patch medians with projected VIO landmarks.

    Args:
        depth_m: Float32[np.ndarray, "h w"] predicted depth in metres.
        u_px: Float64[np.ndarray, "n"] projected columns.
        v_px: Float64[np.ndarray, "n"] projected rows.
        z_vio_m: Float64[np.ndarray, "n"] reference depths in metres.
        patch_radius: Radius of the square sampling patch in pixels.
    """
    return summarize_vio_pairs(sample_vio_pairs(depth_m, u_px, v_px, z_vio_m, patch_radius))


def resize_depth_bilinear(depth_m: Float32[np.ndarray, "h w"], out_width: int, out_height: int) -> Float32[np.ndarray, "out_h out_w"]:
    """Resize metric depth without changing its units.

    Args:
        depth_m: Float32[np.ndarray, "h w"] input depth in metres.
        out_width: Output columns.
        out_height: Output rows.
    """
    if depth_m.shape == (out_height, out_width):
        return depth_m
    image: Image.Image = Image.fromarray(depth_m).resize((out_width, out_height), resample=Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class DumpEvalReport:
    """Evaluation results at the reference resolution."""

    label: str
    """Run or model name."""
    width: int
    """Original dump width in pixels."""
    height: int
    """Original dump height in pixels."""
    n_frames: int
    """Number of prediction frames read."""
    vs_reference: DepthComparisonMetrics | None
    """Dense scores when reference maps were requested."""
    vs_vio: VioMetricSummary | None
    """Pooled sparse scores when projected landmarks were requested."""
