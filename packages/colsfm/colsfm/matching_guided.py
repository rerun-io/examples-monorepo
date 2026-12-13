"""Pose-guided matching on unit camera rays."""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pycolmap
import torch
from jaxtyping import Bool, Float, Float32, Int64
from torch import Tensor

from colsfm.database import ImagePair
from colsfm.frames_meta import KeyframeMeta


def roll_deg(relative: pycolmap.Rigid3d) -> float:
    """Absolute in-plane rotation from the first camera to the second."""
    rotation = relative.rotation.matrix()
    return abs(math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])))


def split_pairs(pairs: Sequence[ImagePair], poses: Mapping[int, pycolmap.Rigid3d], threshold_deg: float) -> tuple[list[ImagePair], list[ImagePair]]:
    """Partition pairs without changing their direction or relative order."""
    low: list[ImagePair] = []
    high: list[ImagePair] = []
    for i, j in pairs:
        relative: pycolmap.Rigid3d = poses[j].inverse() * poses[i]
        (high if roll_deg(relative) > threshold_deg else low).append((i, j))
    return low, high


def epipolar_mask(
    first: Float32[Tensor, "b n 3"],
    second: Float32[Tensor, "b m 3"],
    rotation: Float32[Tensor, "b 3 3"],
    translation: Float32[Tensor, "b 3"],
    tolerance_deg: float,
) -> Bool[Tensor, "b n m"]:
    """Test plane distance on the unit sphere, or ray agreement for coincident optical centres."""
    rotated: Float32[Tensor, "b n 3"] = first @ rotation.transpose(1, 2)
    baseline: Float32[Tensor, "b 1 1"] = translation.norm(dim=1)[:, None, None]
    pure: Bool[Tensor, "b 1 1"] = baseline <= 1e-4
    normal: Float32[Tensor, "b n 3"] = torch.linalg.cross(translation[:, None] / baseline.clamp_min(1e-4), rotated)
    # The epipole defines no plane, so a zero normal must accept every ray.
    angle: float = math.radians(tolerance_deg)
    axis: Float32[Tensor, "b n 3"] = torch.where(pure, -rotated, normal)
    residual: Float32[Tensor, "b n m"] = axis @ second.transpose(1, 2)
    limit: Float32[Tensor, "b n 1"] = torch.where(pure, -math.cos(angle), normal.norm(dim=2, keepdim=True) * math.sin(angle))
    return (residual <= limit) & (residual >= torch.where(pure, -2.0, -limit))


def mutual_matches(similarity: Float[Tensor, "b n m"], ratio: float, min_cosine: float) -> Int64[Tensor, "b n"]:
    """Return target indices or -1. Consume the masked similarities to avoid a second dense buffer."""
    best, target = similarity.max(dim=2)
    source: Int64[Tensor, "b n"] = similarity.argmax(dim=1).gather(1, target)
    mutual: Bool[Tensor, "b n"] = source == torch.arange(similarity.shape[1], device=similarity.device)
    similarity.scatter_(2, target.unsqueeze(-1), -torch.inf)
    runner_up: Float32[Tensor, "b n"] = similarity.amax(dim=2).float()
    # Squared Euclidean distances on L2-normalized descriptors equal 2*(1-cosine).
    distinct: Bool[Tensor, "b n"] = (1.0 - best.float()) <= ratio**2 * (1.0 - runner_up)
    return torch.where(mutual & distinct & (runner_up < best) & (best >= min_cosine), target, -1)


def select_revisit_anchors(
    pairs: Sequence[ImagePair], keyframes: Mapping[int, KeyframeMeta], *, rig_stride: int, min_per_camera_pair: int
) -> tuple[list[ImagePair], list[ImagePair]]:
    """Pick one overlapping view per rig-time cell, then cover underrepresented camera pairs."""
    if not pairs or rig_stride <= 1:
        return list(pairs), []

    timestamps = sorted({frame.timestamp_microseconds for frame in keyframes.values()})
    indices: dict[int, int] = {timestamp: index for index, timestamp in enumerate(timestamps)}
    best: dict[tuple[int, int], tuple[float, ImagePair]] = {}
    groups: dict[tuple[int, int], list[tuple[int, int, float, ImagePair]]] = {}
    for pair in pairs:
        left, right = keyframes[pair[0]], keyframes[pair[1]]
        start, end = sorted((indices[left.timestamp_microseconds], indices[right.timestamp_microseconds]))
        cell = (start // rig_stride, end // rig_stride)
        a, b = left.world_T_cam, right.world_T_cam
        score: float = -float(np.dot(a.rotation.matrix()[:, 2], b.rotation.matrix()[:, 2])) + 0.1 * float(np.linalg.norm(a.translation - b.translation))
        if cell not in best or score < best[cell][0]:
            best[cell] = (score, pair)
        if min_per_camera_pair:
            first, second = sorted((left.camera_params_id, right.camera_params_id))
            groups.setdefault((first, second), []).append((start, end, score, pair))

    chosen: set[ImagePair] = {pair for _, pair in best.values()}
    for group in groups.values():
        count: int = sum(pair in chosen for *_, pair in group)
        if count >= min_per_camera_pair:
            continue
        step: int = max(1, len(group) // min_per_camera_pair)
        for *_, pair in sorted(group)[::step][:min_per_camera_pair]:
            if pair not in chosen:
                chosen.add(pair)
                count += 1
                if count == min_per_camera_pair:
                    break

    return [pair for pair in pairs if pair in chosen], [pair for pair in pairs if pair not in chosen]
