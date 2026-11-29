"""Dependency-light, depth-aware Goliath40 rasterization."""

from __future__ import annotations

import cv2
import numpy as np

from fdanyone.config import INFERENCE, SKELETON
from fdanyone.skeleton.keypoints import EXTRA_KEYPOINT_IDS, LINKS, VISIBLE_KEYPOINT_IDS, keypoint_color

_BODY_SCALE_SEGMENTS = (
    (("left-shoulder",), ("right-shoulder",), 0.26),
    (("left-hip",), ("right-hip",), 0.18),
    (("left-shoulder", "right-shoulder"), ("left-hip", "right-hip"), 0.32),
    (("left-shoulder",), ("left-hip",), 0.32),
    (("right-shoulder",), ("right-hip",), 0.32),
    (("left-shoulder",), ("left-elbow",), 0.19),
    (("right-shoulder",), ("right-elbow",), 0.19),
    (("left-elbow",), ("left-wrist",), 0.16),
    (("right-elbow",), ("right-wrist",), 0.16),
    (("left-hip",), ("left-knee",), 0.245),
    (("right-hip",), ("right-knee",), 0.245),
    (("left-knee",), ("left-ankle",), 0.245),
    (("right-knee",), ("right-ankle",), 0.245),
)
_BODY_CENTER_NAMES = ("left-shoulder", "right-shoulder", "left-hip", "right-hip")


def _name_index(names) -> dict[str, int]:
    normalized = [str(name).strip().lower().replace("_", "-") for name in names]
    mapping = dict(zip(normalized, range(len(normalized)), strict=True))
    if len(mapping) != len(normalized):
        raise ValueError("Keypoint names must be unique after normalization.")
    return mapping


def estimate_body_height(keypoints_3d: np.ndarray, names) -> float:
    """Robustly infer physical body height from stable anatomical segments."""

    points = np.asarray(keypoints_3d, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (len(names), 3):
        raise ValueError(f"Expected keypoints [frames,{len(names)},3], got {points.shape}.")
    mapping = _name_index(names)
    required = {name for first, second, _ in _BODY_SCALE_SEGMENTS for group in (first, second) for name in group}
    missing = sorted(required - mapping.keys())
    if missing:
        raise ValueError(f"Missing body-scale keypoints: {missing}.")

    frame_heights = []
    for frame in points:
        candidates = []
        for first, second, height_ratio in _BODY_SCALE_SEGMENTS:
            point_a = frame[[mapping[name] for name in first]].mean(axis=0)
            point_b = frame[[mapping[name] for name in second]].mean(axis=0)
            length = float(np.linalg.norm(point_a - point_b))
            if np.isfinite(length) and length > 0:
                candidates.append(length / height_ratio)
        if candidates:
            frame_heights.append(float(np.median(candidates)))
    heights = np.asarray(frame_heights, dtype=np.float64)
    heights = heights[np.isfinite(heights) & (heights > 0)]
    if not heights.size:
        raise ValueError("Cannot estimate body height from the supplied keypoints.")
    if heights.size >= 5:
        lower, upper = np.percentile(heights, [10.0, 90.0])
        trimmed = heights[(heights >= lower) & (heights <= upper)]
        if trimmed.size:
            heights = trimmed
    return float(np.median(heights))


def projected_body_scales(
    keypoint_depths: np.ndarray,
    names,
    body_height_3d: float,
    focal_px: float,
) -> np.ndarray:
    """Convert physical body height and camera depth to per-frame pixel scale."""

    depths = np.asarray(keypoint_depths, dtype=np.float64)
    if depths.ndim != 2 or depths.shape[1] != len(names):
        raise ValueError(f"Expected keypoint depths [frames,{len(names)}], got {depths.shape}.")
    if not np.isfinite(body_height_3d) or body_height_3d <= 0:
        raise ValueError("body_height_3d must be positive and finite.")
    if not np.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("focal_px must be positive and finite.")
    mapping = _name_index(names)
    missing = [name for name in _BODY_CENTER_NAMES if name not in mapping]
    if missing:
        raise ValueError(f"Missing body-center keypoints: {missing}.")
    center_depths = depths[:, [mapping[name] for name in _BODY_CENTER_NAMES]]
    valid = np.isfinite(center_depths) & (center_depths > 1e-6)
    counts = valid.sum(axis=1)
    mean_depths = np.full(depths.shape[0], np.nan, dtype=np.float64)
    enough = counts >= 2
    mean_depths[enough] = np.where(valid, center_depths, 0.0).sum(axis=1)[enough] / counts[enough]
    scales = np.full(depths.shape[0], np.nan, dtype=np.float32)
    scales[enough] = (body_height_3d * focal_px / mean_depths[enough]).astype(np.float32)
    return scales


PRIMITIVE_FIELDS: int = 10
"""A primitive row: x1, y1, x2, y2 (integer pixels on the render canvas), depth1, depth2, radius, R, G, B. A disc is a
capsule whose ends coincide."""


def render_size(output_height: int, output_width: int) -> tuple[int, int]:
    """The canvas the skeleton is drawn on before its area downscale to the output (the reference renderer's rule)."""

    canvas_scale = max(1.0, INFERENCE.skeleton_max_dimension / max(output_height, output_width))
    return int(round(output_height * canvas_scale)), int(round(output_width * canvas_scale))


def goliath40_primitives(
    keypoints: np.ndarray,
    depths: np.ndarray,
    scores: np.ndarray,
    *,
    canvas_height: int,
    canvas_width: int,
    output_height: int,
    output_width: int,
    score_threshold: float = 0.3,
    body_scale_px: float | None = None,
) -> np.ndarray:
    """One frame's Goliath40 skeleton as capsules and discs in draw order (``[n, PRIMITIVE_FIELDS]``), with the
    reference Sapiens2 sizing rules: links first (in ``LINKS`` order), then the keypoint discs. Each pixel takes the
    colour of the nearest primitive covering it, the later one on a tie (a z-buffer filled in this order)."""

    render_height, render_width = render_size(output_height, output_width)
    points = np.asarray(keypoints, dtype=np.float32).copy()
    points[:, 0] *= render_width / canvas_width
    points[:, 1] *= render_height / canvas_height
    depths = np.asarray(depths, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    line_scale = render_height / 1024.0
    if body_scale_px is not None and np.isfinite(body_scale_px) and body_scale_px > 0:
        keypoint_scale = render_height / canvas_height
        line_scale = max(
            0.25,
            float(body_scale_px) * keypoint_scale / SKELETON.draw_body_reference_px,
        )
    base_radius = max(1, int(round(2 * line_scale)))
    base_thickness = max(1, int(round(2 * line_scale)))
    primitives: list[tuple[float, ...]] = []
    point_items: dict[int, tuple[tuple[int, int], float, int, tuple[int, int, int]]] = {}

    def disc(point: tuple[int, int], depth: float, radius: int, color: tuple[int, int, int]) -> None:
        if np.isfinite(depth) and depth > 0:
            primitives.append((*point, *point, depth, depth, float(max(1, int(radius))), *color))

    def remember(index: int, radius: int) -> None:
        if scores[index] < score_threshold or not np.isfinite(points[index]).all():
            return
        item = ((int(round(points[index, 0])), int(round(points[index, 1]))), float(depths[index]), radius, keypoint_color(index))
        if index not in point_items or radius > point_items[index][2]:
            point_items[index] = item

    for _, first, second, color, major in LINKS:
        if min(float(scores[first]), float(scores[second])) < score_threshold or not np.isfinite(points[[first, second]]).all():
            continue
        p1 = (int(round(points[first, 0])), int(round(points[first, 1])))
        p2 = (int(round(points[second, 0])), int(round(points[second, 1])))
        d1, d2 = float(depths[first]), float(depths[second])
        thickness = base_thickness * (2 if major else 1)
        if np.isfinite(d1) and np.isfinite(d2) and max(d1, d2) > 0:
            if p1 == p2:
                disc(p1, (d1 + d2) / 2.0, max(1, thickness // 2), color)
            else:
                primitives.append((*p1, *p2, d1, d2, max(0.5, thickness / 2.0), *color))
        radius = max(1, int(round(base_radius * (1.75 if major else 1.0))))
        remember(first, radius)
        remember(second, radius)

    for index in EXTRA_KEYPOINT_IDS:
        remember(index, max(2, int(round(base_radius * 1.5))))
    for index, (point, depth, radius, color) in point_items.items():
        if index in VISIBLE_KEYPOINT_IDS:
            disc(point, depth, radius, color)
    return np.asarray(primitives, dtype=np.float64).reshape(-1, PRIMITIVE_FIELDS)


def rasterize_primitives(primitives: np.ndarray, height: int, width: int) -> np.ndarray:
    """The reference rasterizer (numpy, one frame): RGB uint8 ``[height, width, 3]`` of ``goliath40_primitives``.

    A pixel centre (x, y) is covered when its distance to the segment is at most the radius; it keeps the primitive
    with the smallest positive interpolated depth, the later one on a tie. The GPU rasterizer
    (``fdanyone.skeleton.gpu_render``) gives the same pixels.
    """

    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    z_buffer = np.full((height, width), np.inf, dtype=np.float32)
    yy, xx = np.mgrid[0:height, 0:width]
    for x1, y1, x2, y2, d1, d2, radius, red, green, blue in primitives:
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx * dx + dy * dy
        t = np.clip(((xx - x1) * dx + (yy - y1) * dy) / length_sq, 0.0, 1.0) if length_sq > 0 else np.zeros_like(xx, dtype=np.float64)
        inside = (xx - (x1 + t * dx)) ** 2 + (yy - (y1 + t * dy)) ** 2 <= radius**2
        depth = (d1 + t * (d2 - d1)).astype(np.float32)
        update = inside & (depth > 0) & (depth <= z_buffer)
        z_buffer[update] = depth[update]
        canvas[update] = (red, green, blue)
    return canvas


def render_goliath40(
    keypoints: np.ndarray,
    depths: np.ndarray,
    scores: np.ndarray,
    *,
    canvas_height: int,
    canvas_width: int,
    output_height: int,
    output_width: int,
    score_threshold: float = 0.3,
    body_scale_px: float | None = None,
) -> np.ndarray:
    """One RGB frame with the reference Sapiens2 sizing rules (the CPU reference of the GPU renderer)."""

    primitives = goliath40_primitives(
        keypoints, depths, scores, canvas_height=canvas_height, canvas_width=canvas_width, output_height=output_height,
        output_width=output_width, score_threshold=score_threshold, body_scale_px=body_scale_px,
    )  # fmt: skip
    render_height, render_width = render_size(output_height, output_width)
    canvas = rasterize_primitives(primitives, render_height, render_width)
    if (render_height, render_width) != (output_height, output_width):
        canvas = cv2.resize(canvas, (output_width, output_height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(canvas)
