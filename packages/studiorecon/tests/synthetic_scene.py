"""A small room with two moving people, ray-cast from a ring of cameras: every quantity a stage estimates is known.

The room is a box with checkered walls. A person is an ellipsoid of one colour that walks on a line. Cameras stand in a
ring and look at the middle; pixel centres are integers, as everywhere in the package. World: z up, metres.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from open4dgs.catalog_clip import MultiViewClip

    from studiorecon.contract import Joints
    from studiorecon.masks import ClipPeople

ROOM: np.ndarray = np.array([[-3.0, -3.0, 0.0], [3.0, 3.0, 2.8]])
RADII: np.ndarray = np.array([0.28, 0.28, 0.85])
COLOURS: np.ndarray = np.array([[0.85, 0.2, 0.15], [0.15, 0.3, 0.85]])


@dataclass(frozen=True, slots=True)
class SyntheticScene:
    """The clip and its truth."""

    clip: "MultiViewClip"
    people: "ClipPeople"
    joints: "Joints"
    depth_m: np.ndarray
    """Z-depth of the picture, ``[camera, frame, h, w]``."""
    empty_rgb: np.ndarray
    """The room without people, uint8 ``[camera, h, w, 3]``."""
    empty_depth_m: np.ndarray
    """Z-depth of the empty room, ``[camera, h, w]``."""


def _centres(frame: int) -> np.ndarray:
    """Middle of each person at a frame."""
    return np.array([[-0.7 + 0.03 * frame, -0.5, RADII[2]], [0.6, 0.7 - 0.03 * frame, RADII[2]]])


def _pose(angle: float) -> np.ndarray:
    """world_T_cam, OpenCV axes, on the ring at ``angle``."""
    eye = np.array([2.6 * np.cos(angle), 2.6 * np.sin(angle), 1.6])
    forward = np.array([0.0, 0.0, 0.9]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
    pose[:3, 3] = eye
    return pose


def _walls(eye: np.ndarray, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance along each ray (z-depth) to the room's inside, and the colour there."""
    with np.errstate(divide="ignore"):
        hits = np.where(rays > 0, (ROOM[1] - eye) / rays, (ROOM[0] - eye) / rays)
    axis = hits.argmin(axis=-1)
    depth = np.take_along_axis(hits, axis[..., None], axis=-1)[..., 0]
    point = eye + rays * depth[..., None]
    checks = np.floor(point * 2.0 + 1e-6).sum(axis=-1) % 2
    base = np.array([[0.75, 0.7, 0.6], [0.55, 0.7, 0.6], [0.6, 0.6, 0.75]])[axis]
    return depth, base * (0.6 + 0.4 * checks[..., None])


def synthetic_scene(
    *, cameras: int = 4, frames: int = 8, size: tuple[int, int] = (160, 120), start: float = 0.0, extra: tuple[float, ...] = ()
) -> SyntheticScene:
    """The scene from ``cameras`` evenly spaced cameras, the first at ``start`` radians, then one camera at each angle of ``extra``.

    Another start, or the extra cameras, give held-out views.
    """
    from open4dgs.catalog_clip import MultiViewClip

    from studiorecon.contract import Joints
    from studiorecon.masks import ClipPeople

    width, height = size
    k_matrix = np.array([[0.62 * width, 0.0, (width - 1) / 2], [0.0, 0.62 * width, (height - 1) / 2], [0.0, 0.0, 1.0]])
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    local = np.stack([(u - k_matrix[0, 2]) / k_matrix[0, 0], (v - k_matrix[1, 2]) / k_matrix[1, 1], np.ones_like(u)], axis=-1)
    poses = [_pose(angle) for angle in (*(start + 2 * np.pi * c / cameras for c in range(cameras)), *extra)]
    cameras = len(poses)
    rgb, ids, depth, empty_rgb, empty_depth = [], [], [], [], []
    for pose in poses:
        eye, rays = pose[:3, 3], local @ pose[:3, :3].T
        wall_depth, wall_colour = _walls(eye, rays)
        empty_rgb.append(wall_colour)
        empty_depth.append(wall_depth)
        for frame in range(frames):
            near, colour, who = wall_depth.copy(), wall_colour.copy(), np.zeros((height, width), dtype=np.uint8)
            for person, centre in enumerate(_centres(frame)):
                o, d = (eye - centre) / RADII, rays / RADII
                a, b, c = (d * d).sum(-1), (d * o).sum(-1), (o * o).sum() - 1.0
                root = b * b - a * c
                hit = (-b - np.sqrt(np.maximum(root, 0.0))) / a
                front = (root > 0) & (hit > 0) & (hit < near)
                stripes = 0.75 + 0.25 * (np.floor((eye + rays * hit[..., None])[..., 2] * 6.0) % 2)
                near[front], who[front] = hit[front], person + 1
                colour[front] = (COLOURS[person] * stripes[..., None])[front]
            rgb.append(colour)
            ids.append(who)
            depth.append(near)
    images = torch.from_numpy((np.stack(rgb) * 255).round().astype(np.uint8)).reshape(cameras, frames, height, width, 3)
    labels = torch.from_numpy(np.stack(ids)).reshape(cameras, frames, height, width)
    # Every joint sits inside the body: a fixed cloud within half of the ellipsoid's radii.
    offsets = np.random.default_rng(0).uniform(-0.5, 0.5, (133, 3)) * RADII
    xyz = np.stack([_centres(frame)[:, None] + offsets for frame in range(frames)], axis=1).astype(np.float32)
    clip = MultiViewClip(
        camera_names=tuple(f"rig_{c:02d}/cam_00" for c in range(cameras)),
        frames=tuple(images),
        valid=tuple(torch.ones((height, width), dtype=torch.bool) for _ in range(cameras)),
        K=torch.from_numpy(np.tile(k_matrix, (cameras, 1, 1)).astype(np.float32)),
        world_T_cam=torch.from_numpy(np.stack(poses).astype(np.float32)),
        fps=30.0,
        frame_indices=torch.arange(frames),
        people=None,
    )
    return SyntheticScene(
        clip=clip,
        people=ClipPeople(ids=tuple(labels), people=(0, 1)),
        joints=Joints(people=(0, 1), frame_indices=np.arange(frames), xyz=xyz, confidence=np.ones((2, frames, 133), dtype=np.float32)),
        depth_m=np.stack(depth).reshape(cameras, frames, height, width).astype(np.float32),
        empty_rgb=(np.stack(empty_rgb) * 255).round().astype(np.uint8),
        empty_depth_m=np.stack(empty_depth).astype(np.float32),
    )
