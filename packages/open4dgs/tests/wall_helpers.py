"""Shared synthetic flat-wall clip and static init-cloud builders for TRiGS tests."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from open4dgs.catalog_clip import MultiViewClip
    from open4dgs.init_cloud import InitCloud


def static_cloud(positions: np.ndarray, *, scales: np.ndarray, color: float = 0.5) -> "InitCloud":
    """A static 2-frame InitCloud with explicit per-row scales."""
    from open4dgs.init_cloud import InitCloud

    n: int = len(positions)
    return InitCloud(
        positions=positions.astype(np.float32),
        velocities=np.zeros((n, 3), np.float32),
        colors=np.full((n, 3), color, np.float32),
        times=np.zeros((n, 1), np.float32),
        frames=np.zeros(n, np.int32),
        frame_start=0,
        frame_end=1,
        keyframe_step=1,
        fps=30.0,
        source_frame_start=0,
        dataset="",
        segment_id="",
        method="wall",
        scales=scales.reshape(n, 1).astype(np.float32),
        is_static=np.ones(n, bool),
        dynamic_allowed=np.zeros(n, bool),
    )


def wall_clip(frames: Sequence[torch.Tensor]) -> "MultiViewClip":
    """A 2-frame multi-camera clip of square cameras at the origin looking at z=+2."""
    from open4dgs.catalog_clip import MultiViewClip

    side: int = int(frames[0].shape[1])
    count: int = len(frames)
    k_matrix: torch.Tensor = torch.tensor([[float(side), 0.0, side / 2.0], [0.0, float(side), side / 2.0], [0.0, 0.0, 1.0]])
    return MultiViewClip(
        camera_names=tuple(f"rig_{i:02d}/cam_00" for i in range(count)),
        frames=tuple(frames),
        valid=(torch.ones(side, side, dtype=torch.bool),) * count,
        K=k_matrix.repeat(count, 1, 1),
        world_T_cam=torch.eye(4).repeat(count, 1, 1),
        fps=30.0,
        frame_indices=torch.arange(2),
        people=None,
    )


def wall_plane(extent: float, grid: int, *, scale: float, color: float = 0.5) -> "InitCloud":
    """A dense static grid on the z=2 plane."""
    x, y = np.meshgrid(np.linspace(-extent, extent, grid, dtype=np.float32), np.linspace(-extent, extent, grid, dtype=np.float32))
    positions = np.stack([x.ravel(), y.ravel(), np.full(x.size, 2.0, np.float32)], axis=-1)
    return static_cloud(positions, scales=np.full(x.size, scale, np.float32), color=color)
