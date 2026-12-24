"""Joins the estimated depth of a painted view to the depth the scene has there."""

import cv2
import numpy as np
from jaxtyping import Bool, Float32
from numpy import ndarray

NEAREST_RATIO: float = 0.1
"""How close a painted surface may come: this many times the nearest rendered depth. Low, so that it moves broken depths only."""


def fit_scale_shift(predicted: Float32[ndarray, " n_pixels"], rendered: Float32[ndarray, " n_pixels"]) -> tuple[float, float]:
    """``scale`` and ``shift`` of the line ``rendered = scale * predicted + shift``.

    The ratio of the medians replaces a falling line, and a handful of pixels changes nothing.
    """
    if len(predicted) <= 10:
        return 1.0, 0.0
    scale, shift = np.polyfit(predicted, rendered, deg=1)
    if scale < 0:
        return float(np.median(rendered) / (np.median(predicted) + 1e-8)), 0.0
    return float(scale), float(shift)


def join_depth(
    rendered: Float32[ndarray, "h w"], predicted: Float32[ndarray, "h w"], holes: Bool[ndarray, "h w"]
) -> Float32[ndarray, "h w"]:
    """``predicted`` moved onto ``rendered`` outside the holes, and smoothly along with it inside them.

    A line fits the whole view; what the line leaves over spreads from the known pixels into the holes by repeated box
    blurs (https://arxiv.org/pdf/2311.13384).
    """
    if not holes.any():
        return rendered
    known: Bool[ndarray, "h w"] = ~holes & (rendered > 0)  # a pinhole too small for the mask renders no depth
    if not known.any():
        return predicted
    scale, shift = fit_scale_shift(predicted[known], rendered[known])
    aligned: Float32[ndarray, "h w"] = (predicted * scale + shift).astype(np.float32)
    left_over: Float32[ndarray, " n_known"] = rendered[known] - aligned[known]
    correction: Float32[ndarray, "h w"] = np.zeros_like(aligned)
    for _ in range(100):
        correction[known] = left_over
        correction = cv2.blur(correction, (15, 15))
    # The fit's shift can push the closest surfaces to the camera or behind it: they stay the closest ones.
    return np.maximum(aligned + correction, max(NEAREST_RATIO * float(rendered[known].min()), 1e-3)).astype(np.float32)
