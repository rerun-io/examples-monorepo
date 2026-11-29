"""The skeleton oracle's inputs (``fixtures/skeleton_oracle.rrd`` holds main's renderer output for them)."""

import numpy as np

CASES: dict[str, tuple[int, int]] = {"fractional": (960, 540), "half": (1024, 576)}
"""Output sizes: drawn at 2048x1152, then area-downscaled by 2.13 (OpenCV's fractional path) and by exactly 2 (its 2x path)."""


def frame_inputs() -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Three frames of keypoints on a 2160x3840 canvas: one with points behind the camera, one with coincident link
    ends (a degenerate link draws a disc), one with a body scale small enough to hit the minimum line width."""
    generator: np.random.Generator = np.random.default_rng(0)
    frames: list[tuple[np.ndarray, np.ndarray, float]] = []
    for scale in (1500.0, 900.0, 120.0):
        xy: np.ndarray = np.stack([generator.uniform(300, 1900, 70), generator.uniform(400, 3500, 70)], 1)
        depth: np.ndarray = generator.uniform(1.5, 4.0, 70)
        frames.append((xy, depth, scale))
    frames[0][1][[3, 17, 40]] = -1.0
    frames[1][0][11] = frames[1][0][13]  # left knee on the left ankle: their link collapses to a disc
    return frames
