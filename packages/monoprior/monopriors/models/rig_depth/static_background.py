"""Persistent static-background depth from fixed synchronized cameras.

For a stationary multi-camera rig, each pixel corresponds to a fixed world-space ray across
the recording. Accumulating per-timestamp depth and confidence maps via a confidence-weighted
temporal median—with moving foreground pixels excluded—produces a low-flicker persistent
background depth map per camera.
"""

from dataclasses import dataclass

import numpy as np
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray


@dataclass(frozen=True, slots=True)
class StaticBackgroundResult:
    """Persistent static-background depth accumulated across timestamps for a fixed rig."""

    depth_m: Float32[ndarray, "s h w"]
    """Confidence-weighted temporal median z-depth in metres; 0 where unobserved."""
    confidence: Float32[ndarray, "s h w"]
    """Aggregated confidence of static observations (median of valid static weights); 0 where unobserved."""
    valid_count: Int64[ndarray, "s h w"]
    """Number of valid static timestamps contributing to each pixel."""


def compute_motion_mask(
    rgb_frames: UInt8[ndarray, "t s h w 3"],
    depth_frames: Float32[ndarray, "t s h w"] | None = None,
    *,
    rgb_threshold: float = 25.0,
    depth_rel_threshold: float = 0.08,
) -> Bool[ndarray, "t s h w"]:
    """Flag moving foreground pixels by deviation from per-pixel temporal medians.

    This is a lightweight fallback when an external segmentation mask (for example from
    SAM3 or dataset labels) is not supplied. Assumes each background pixel is unoccluded
    in a majority of timestamps (``T >= 3``); with only 2 differing timestamps, both
    deviate equally from their midpoint and may be flagged.

    Args:
        rgb_frames: Synchronized RGB frames across timestamps, ``UInt8[ndarray, "t s h w 3"]``.
        depth_frames: Optional metric depth frames, ``Float32[ndarray, "t s h w"]``.
        rgb_threshold: Maximum per-channel RGB deviation from the temporal median before a
            pixel is flagged as moving foreground.
        depth_rel_threshold: Relative depth deviation from the temporal median depth before a
            pixel is flagged as moving foreground.

    Returns:
        Boolean moving-foreground mask, ``Bool[ndarray, "t s h w"]`` (``True`` = moving).

    Raises:
        ValueError: If fewer than one timestamp is supplied or depth shape disagrees with RGB.
    """
    if rgb_frames.shape[0] < 1:
        raise ValueError("compute_motion_mask requires at least one timestamp")
    if depth_frames is not None and depth_frames.shape != rgb_frames.shape[:4]:
        raise ValueError(f"depth_frames shape {depth_frames.shape} does not match rgb_frames {rgb_frames.shape[:4]}")

    num_t: int = rgb_frames.shape[0]
    num_s: int = rgb_frames.shape[1]
    height: int = rgb_frames.shape[2]
    width: int = rgb_frames.shape[3]
    motion: Bool[ndarray, "t s h w"] = np.zeros((num_t, num_s, height, width), dtype=bool)
    for view in range(num_s):
        rgb_view: Float32[ndarray, "t h w 3"] = rgb_frames[:, view].astype(np.float32)
        median_rgb: Float32[ndarray, "h w 3"] = np.median(rgb_view, axis=0).astype(np.float32)
        max_diff: Float32[ndarray, "t h w"] = np.max(np.abs(rgb_view - median_rgb[None]), axis=-1)
        view_motion: Bool[ndarray, "t h w"] = max_diff > np.float32(rgb_threshold)

        if depth_frames is not None:
            depth_view: Float32[ndarray, "t h w"] = depth_frames[:, view]
            valid: Bool[ndarray, "t h w"] = np.isfinite(depth_view) & (depth_view > np.float32(1e-4))
            masked_depth: Float32[ndarray, "t h w"] = np.where(valid, depth_view, np.nan).astype(np.float32)
            has_any: Bool[ndarray, "h w"] = valid.any(axis=0)
            median_depth: Float32[ndarray, "h w"] = np.zeros((height, width), dtype=np.float32)
            if has_any.any():
                median_depth[has_any] = np.nanmedian(masked_depth[:, has_any], axis=0).astype(np.float32)
            safe_med: Float32[ndarray, "h w"] = np.where(has_any, median_depth, np.float32(1.0))
            rel_diff: Float32[ndarray, "t h w"] = np.abs(depth_view - safe_med[None]) / safe_med[None]
            view_motion |= valid & has_any[None] & (rel_diff > np.float32(depth_rel_threshold))

        motion[:, view] = view_motion
    return motion


def _weighted_median_view(
    depths_thw: Float32[ndarray, "t h w"],
    weights_thw: Float32[ndarray, "t h w"],
    *,
    min_observations: int,
) -> tuple[Float32[ndarray, "h w"], Float32[ndarray, "h w"], Int64[ndarray, "h w"]]:
    """Compute exact confidence-weighted temporal median for one camera view."""
    num_t: int = depths_thw.shape[0]
    height: int = depths_thw.shape[1]
    width: int = depths_thw.shape[2]
    n_pix: int = height * width

    d_flat: Float32[ndarray, "t n"] = depths_thw.reshape(num_t, n_pix)
    w_flat: Float32[ndarray, "t n"] = weights_thw.reshape(num_t, n_pix)
    valid: Bool[ndarray, "t n"] = w_flat > np.float32(0.0)
    counts: Int64[ndarray, "n"] = valid.sum(axis=0, dtype=np.int64)

    # Place invalid samples at +inf with weight 0 so they sort to the end and never affect cumulative weights.
    sort_keys: Float32[ndarray, "t n"] = np.where(valid, d_flat, np.float32(np.inf))
    order: Int64[ndarray, "t n"] = np.argsort(sort_keys, axis=0, kind="mergesort")
    d_sorted: Float32[ndarray, "t n"] = np.take_along_axis(d_flat, order, axis=0)
    w_sorted: Float64[ndarray, "t n"] = np.take_along_axis(w_flat, order, axis=0).astype(np.float64)

    cum_w: Float64[ndarray, "t n"] = np.cumsum(w_sorted, axis=0)
    total_w: Float64[ndarray, "n"] = cum_w[-1]
    half_w: Float64[ndarray, "n"] = 0.5 * total_w

    # Lower weighted median: first index with cum_w >= 0.5 * total_w.
    # Upper weighted median: first index with cum_w > 0.5 * total_w (clipped to last valid index).
    # Averaging both matches numpy.median on symmetric even-weight ties.
    lo_idx: Int64[ndarray, "n"] = np.argmax(cum_w >= half_w[None, :], axis=0).astype(np.int64)
    gt_half: Bool[ndarray, "t n"] = cum_w > half_w[None, :]
    hi_raw: Int64[ndarray, "n"] = np.argmax(gt_half, axis=0).astype(np.int64)
    last_valid: Int64[ndarray, "n"] = np.maximum(counts - 1, 0)
    hi_idx: Int64[ndarray, "n"] = np.where(gt_half.any(axis=0), np.minimum(hi_raw, last_valid), last_valid)

    col_idx: Int64[ndarray, "n"] = np.arange(n_pix, dtype=np.int64)
    d_lo: Float32[ndarray, "n"] = d_sorted[lo_idx, col_idx]
    d_hi: Float32[ndarray, "n"] = d_sorted[hi_idx, col_idx]
    med_depth: Float32[ndarray, "n"] = (0.5 * (d_lo + d_hi)).astype(np.float32)

    ok: Bool[ndarray, "n"] = (counts >= min_observations) & (total_w > 0.0)
    out_depth: Float32[ndarray, "n"] = np.where(ok, med_depth, np.float32(0.0)).astype(np.float32)
    # Report exact median of valid positive weights as the persistent background confidence.
    w_valid: Float64[ndarray, "t n"] = np.where(valid, w_flat.astype(np.float64), np.nan)
    med_w: Float64[ndarray, "n"] = np.zeros(n_pix, dtype=np.float64)
    if ok.any():
        med_w[ok] = np.nanmedian(w_valid[:, ok], axis=0)
    out_conf: Float32[ndarray, "n"] = np.where(ok, med_w, 0.0).astype(np.float32)
    return out_depth.reshape(height, width), out_conf.reshape(height, width), counts.reshape(height, width)


def estimate_static_background(
    depths_m: Float32[ndarray, "t s h w"],
    confidences: Float32[ndarray, "t s h w"],
    foreground_masks: Bool[ndarray, "t s h w"] | None = None,
    *,
    min_depth_m: float = 1e-4,
    min_observations: int = 1,
) -> StaticBackgroundResult:
    """Estimate persistent static-background depth by confidence-weighted temporal median.

    Args:
        depths_m: Per-timestamp metric z-depth maps, ``Float32[ndarray, "t s h w"]``.
        confidences: Positive per-pixel confidence weights, ``Float32[ndarray, "t s h w"]``.
        foreground_masks: Optional moving-foreground mask, ``Bool[ndarray, "t s h w"]``;
            pixels marked ``True`` are excluded from the static background estimate.
        min_depth_m: Positive depth floor below which pixels are treated as invalid.
        min_observations: Minimum number of valid static timestamps required per pixel.

    Returns:
        Persistent background depth, aggregated confidence, and valid observation counts.

    Raises:
        ValueError: If array shapes disagree, ``depths_m`` is empty, or ``min_observations < 1``.
    """
    if depths_m.shape[0] < 1:
        raise ValueError("estimate_static_background requires at least one timestamp")
    if confidences.shape != depths_m.shape:
        raise ValueError(f"confidences shape {confidences.shape} does not match depths_m {depths_m.shape}")
    if foreground_masks is not None and foreground_masks.shape != depths_m.shape:
        raise ValueError(f"foreground_masks shape {foreground_masks.shape} does not match depths_m {depths_m.shape}")
    if min_observations < 1:
        raise ValueError(f"min_observations must be at least 1, got {min_observations}")

    num_s: int = depths_m.shape[1]
    height: int = depths_m.shape[2]
    width: int = depths_m.shape[3]
    out_depth: Float32[ndarray, "s h w"] = np.zeros((num_s, height, width), dtype=np.float32)
    out_conf: Float32[ndarray, "s h w"] = np.zeros((num_s, height, width), dtype=np.float32)
    out_count: Int64[ndarray, "s h w"] = np.zeros((num_s, height, width), dtype=np.int64)

    for view in range(num_s):
        d_view: Float32[ndarray, "t h w"] = depths_m[:, view]
        c_view: Float32[ndarray, "t h w"] = confidences[:, view]
        valid: Bool[ndarray, "t h w"] = (
            np.isfinite(d_view) & (d_view > np.float32(min_depth_m)) & np.isfinite(c_view) & (c_view > np.float32(0.0))
        )
        if foreground_masks is not None:
            valid &= ~foreground_masks[:, view]
        w_view: Float32[ndarray, "t h w"] = np.where(valid, c_view, np.float32(0.0)).astype(np.float32)
        view_result: tuple[Float32[ndarray, "h w"], Float32[ndarray, "h w"], Int64[ndarray, "h w"]] = _weighted_median_view(
            d_view, w_view, min_observations=min_observations
        )
        out_depth[view] = view_result[0]
        out_conf[view] = view_result[1]
        out_count[view] = view_result[2]

    return StaticBackgroundResult(depth_m=out_depth, confidence=out_conf, valid_count=out_count)


def apply_persistent_background(
    depth_m: Float32[ndarray, "s h w"],
    confidence: Float32[ndarray, "s h w"],
    background: StaticBackgroundResult,
    foreground_mask: Bool[ndarray, "s h w"] | None = None,
    *,
    depth_rel_tolerance: float = 0.05,
) -> tuple[Float32[ndarray, "s h w"], Float32[ndarray, "s h w"]]:
    """Substitute persistent static-background depth on non-foreground pixels of one timestamp.

    Args:
        depth_m: Single-timestamp depth map, ``Float32[ndarray, "s h w"]``.
        confidence: Single-timestamp confidence map, ``Float32[ndarray, "s h w"]``.
        background: Precomputed persistent static background for the same rig.
        foreground_mask: Optional boolean mask (``True`` = moving foreground to preserve).
            When omitted, pixels whose depth is missing or within ``depth_rel_tolerance`` of
            ``background.depth_m`` snap to the persistent background.
        depth_rel_tolerance: Relative depth band used to identify static pixels when
            ``foreground_mask`` is ``None``.

    Returns:
        Stabilized ``(depth_m, confidence)`` pair for the timestamp.
    """
    if depth_m.shape != background.depth_m.shape or confidence.shape != background.depth_m.shape:
        raise ValueError("depth_m, confidence, and background.depth_m must share shape (s, h, w)")
    has_bg: Bool[ndarray, "s h w"] = np.isfinite(background.depth_m) & (background.depth_m > np.float32(0.0))
    if foreground_mask is not None:
        if foreground_mask.shape != depth_m.shape:
            raise ValueError(f"foreground_mask shape {foreground_mask.shape} does not match depth_m {depth_m.shape}")
        use_bg: Bool[ndarray, "s h w"] = has_bg & ~foreground_mask
    else:
        missing: Bool[ndarray, "s h w"] = ~np.isfinite(depth_m) | (depth_m <= np.float32(0.0))
        safe_bg: Float32[ndarray, "s h w"] = np.where(has_bg, background.depth_m, np.float32(1.0))
        close_to_bg: Bool[ndarray, "s h w"] = np.abs(depth_m - safe_bg) / safe_bg <= np.float32(depth_rel_tolerance)
        use_bg = has_bg & (missing | close_to_bg)

    safe_conf: Float32[ndarray, "s h w"] = np.where(
        np.isfinite(confidence) & (confidence > np.float32(0.0)), confidence, np.float32(0.0)
    ).astype(np.float32)
    safe_bg_conf: Float32[ndarray, "s h w"] = np.where(
        np.isfinite(background.confidence) & (background.confidence > np.float32(0.0)),
        background.confidence,
        np.float32(0.0),
    ).astype(np.float32)
    merged_depth: Float32[ndarray, "s h w"] = np.where(use_bg, background.depth_m, depth_m).astype(np.float32)
    merged_conf: Float32[ndarray, "s h w"] = np.where(
        use_bg, np.maximum(safe_conf, safe_bg_conf), safe_conf
    ).astype(np.float32)
    return merged_depth, merged_conf
