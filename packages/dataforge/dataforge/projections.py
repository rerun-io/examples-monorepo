"""Shared vectorised camera projection and columnar ``projections`` layer writer.

Every dataset keeps its exact camera lens equations (Brown-Conrady rational/pinhole,
Kannala-Brandt fisheye62, Aria thin-prism fisheye624, DoubleSphere, Vicon radial).
A :class:`ProjectionCamera` is pure geometry (typed :data:`CameraPose` + :class:`Lens`);
Rerun entity paths are bound only at :func:`write_projections_layer`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol, TypeAlias, runtime_checkable

import cv2
import numpy as np
import rerun as rr
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from simplecv.camera_parameters import BrownConradyDistortion, Fisheye62Parameters, Fisheye624Parameters
from simplecv.sensors.camera import fisheye624
from simplecv.sensors.camera.base_camera import pixels_in_image
from simplecv.sensors.camera.brown_conrady import project_brown_conrady
from simplecv.sensors.camera.fisheye62 import project_fisheye62

from dataforge import hands


@dataclass(frozen=True, slots=True)
class StaticPose:
    """Static camera pose stored directly as ``cam_T_world`` ``[4, 4]``."""

    cam_T_world: Float64[ndarray, "4 4"]
    """World-to-camera 4x4 transform."""

    @classmethod
    def from_world_T_cam(cls, world_T_cam: Float64[ndarray, "4 4"]) -> StaticPose:
        """Invert a static ``world_T_cam`` transform once."""
        return cls(cam_T_world=np.linalg.inv(world_T_cam))


@dataclass(frozen=True, slots=True)
class MovingPose:
    """Per-frame moving camera pose stored as ``world_T_cam`` ``[t, 4, 4]``."""

    world_T_cam: Float64[ndarray, "t 4 4"]
    """Per-frame camera-to-world 4x4 transforms; NaN rows mark pose dropouts."""


CameraPose: TypeAlias = StaticPose | MovingPose
"""Static ``cam_T_world`` or per-frame moving ``world_T_cam`` pose."""


def _clip_pixels_f32(pixels_f64: Float64[ndarray, "n 2"], size: tuple[int, int] | None) -> Float32[ndarray, "n 2"]:
    """Round float64 pixels to float32 and optionally mask pixels outside ``[0, w) x [0, h)`` to NaN."""
    pixels: Float32[ndarray, "n 2"] = pixels_f64.astype(np.float32)
    if size is not None and len(pixels):
        outside: Bool[ndarray, "n"] = ~pixels_in_image(pixels, size[0], size[1])
        if np.any(outside):
            pixels[outside] = np.nan
    return pixels


@runtime_checkable
class Lens(Protocol):
    """Camera-frame lens projecting 3D camera-frame points to float32 image pixels with visibility bounds.

    Each lens owns its native visibility bounds:
    - ``BrownConradyLens`` and ``CallableLens`` (when ``size`` is set): round to float32 and clip to ``[0, w) x [0, h)``.
    - ``Fisheye62Lens``: forward-depth, fold bound, and ``[0, w) x [0, h)`` in float64 (``project_fisheye62``).
    - ``Fisheye624Lens``: ``z > 0``, ``max_solid_angle`` cone, ``[-0.5, w - 0.5] x [-0.5, h - 0.5]``, and optional ``valid_radius`` in float64.
    """

    def project_cam(
        self, points_cam: Float64[ndarray, "n 3"], frame_indices: Int64[ndarray, "n"] | None = None
    ) -> Float32[ndarray, "n 2"]:
        """Project camera-frame points to float32 pixels; invisible/invalid points become NaN."""
        ...


def calibrated_radius(K: Float64[ndarray, "3 3"], distortion: Float64[ndarray, "c"], size: tuple[int, int]) -> float:
    """How far off axis (``hypot(x, y) / z``) a lens is calibrated: 5% past its image corners' rays. ``distortion`` is in OpenCV order."""
    width, height = size
    corners = np.array([[0.0, 0.0], [width - 1.0, 0.0], [0.0, height - 1.0], [width - 1.0, height - 1.0]]).reshape(-1, 1, 2)
    return 1.05 * float(np.linalg.norm(cv2.undistortPoints(corners, K, distortion).reshape(-1, 2), axis=1).max())


@dataclass(frozen=True, slots=True)
class BrownConradyLens:
    """Extrinsics-free OpenCV pinhole / Brown-Conrady lens with image-size bounds."""

    K: Float64[ndarray, "3 3"]
    """Camera intrinsics matrix."""
    distortion: BrownConradyDistortion | None
    """Optional Brown-Conrady rational/tangential/prism/tilt distortion; None for ideal pinhole."""
    size: tuple[int, int]
    """Image ``(width, height)`` in pixels."""
    max_radius: float | None = None
    """Points farther off axis than this ``hypot(x, y) / z`` become NaN (``calibrated_radius``): beyond the image
    corners' rays the polynomial can fold them back into the image. None applies the equations everywhere."""

    def project_cam(
        self, points_cam: Float64[ndarray, "n 3"], frame_indices: Int64[ndarray, "n"] | None = None
    ) -> Float32[ndarray, "n 2"]:
        pixels: Float32[ndarray, "n 2"] = _clip_pixels_f32(project_brown_conrady(points_cam, self.K, self.distortion), self.size)
        if self.max_radius is not None:
            pixels[np.hypot(points_cam[:, 0], points_cam[:, 1]) > self.max_radius * points_cam[:, 2]] = np.nan
        return pixels


@dataclass(frozen=True, slots=True)
class Fisheye62Lens:
    """Kannala-Brandt FISHEYE62 lens adapter (owns its fold bound, forward-depth and image bounds)."""

    camera: Fisheye62Parameters
    """Typed FISHEYE62 camera intrinsics and distortion."""

    def project_cam(
        self, points_cam: Float64[ndarray, "n 3"], frame_indices: Int64[ndarray, "n"] | None = None
    ) -> Float32[ndarray, "n 2"]:
        return project_fisheye62(points_cam, self.camera).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Fisheye624Lens:
    """Aria FISHEYE624 lens supporting static or per-frame ``[t, 15]`` intrinsics."""

    camera: Fisheye624Parameters
    """Static calibration (provides image size, cone angle, valid radius, and static params)."""
    frame_params: Float64[ndarray, "t 15"] | None = None
    """Optional per-frame 15-element parameters overriding ``camera.params``."""

    def project_cam(
        self, points_cam: Float64[ndarray, "n 3"], frame_indices: Int64[ndarray, "n"] | None = None
    ) -> Float32[ndarray, "n 2"]:
        return fisheye624.project(
            self.camera,
            points_cam,
            frame_params=self.frame_params,
            frame_indices=frame_indices if self.frame_params is not None else None,
        ).astype(np.float32)


@dataclass(frozen=True, slots=True)
class CallableLens:
    """Adapter for custom camera-frame lenses (e.g. DoubleSphere, Vicon radial)."""

    fn: Callable[[Float64[ndarray, "n 3"]], Float64[ndarray, "n 2"]]
    """Camera-frame projection function ``points_cam -> pixels_f64``."""
    size: tuple[int, int] | None = None
    """Optional ``(width, height)`` bounds clip in float32; None leaves lens bounds unchanged."""

    def project_cam(
        self, points_cam: Float64[ndarray, "n 3"], frame_indices: Int64[ndarray, "n"] | None = None
    ) -> Float32[ndarray, "n 2"]:
        return _clip_pixels_f32(self.fn(points_cam), self.size)


@dataclass(frozen=True, slots=True)
class ProjectionCamera:
    """Pure camera geometry: typed pose (static or moving) plus camera-frame lens."""

    pose: CameraPose
    """Static ``cam_T_world`` or moving ``world_T_cam`` pose."""
    lens: Lens
    """Camera-frame lens projecting 3D camera-frame points to float32 pixels."""


def _extract_finite_points(
    points: Float32[ndarray, "t k 3"] | Float64[ndarray, "t k 3"],
) -> tuple[Int64[ndarray, "m"], Float64[ndarray, "m 3"], Int64[ndarray, "m"]]:
    """Extract finite ``[t, k, 3]`` points once as ``(flat_idx, pts_world_f64, frames)``."""
    finite: Bool[ndarray, "t k"] = np.isfinite(points[..., 0]) & np.isfinite(points[..., 1]) & np.isfinite(points[..., 2])
    flat_idx: Int64[ndarray, "m"] = np.flatnonzero(finite)
    pts_world: Float64[ndarray, "m 3"] = points.reshape(-1, 3)[flat_idx].astype(np.float64, copy=False)
    frames: Int64[ndarray, "m"] = flat_idx // points.shape[1] if points.shape[1] else np.empty(0, dtype=np.int64)
    return flat_idx, pts_world, frames


MOVING_CHUNK_POINTS: int = 65_536
"""Points a moving pose transforms at once: their per-point rotations stay a few MB however long the episode."""


def _to_camera(
    pose: CameraPose,
    pts_world: Float64[ndarray, "m 3"],
    frames: Int64[ndarray, "m"],
) -> tuple[Float64[ndarray, "p 3"], Int64[ndarray, "p"] | None]:
    """Transform extracted world points into camera frame; ``keep=None`` means all points were kept."""
    if isinstance(pose, StaticPose):
        if not np.isfinite(pose.cam_T_world).all():
            return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.int64)
        return pts_world @ pose.cam_T_world[:3, :3].T + pose.cam_T_world[:3, 3], None

    world_T_cam: Float64[ndarray, "t 4 4"] = pose.world_T_cam
    posed: Bool[ndarray, "t"] = np.isfinite(world_T_cam.reshape(len(world_T_cam), 16)).all(axis=1)
    keep: Int64[ndarray, "p"] = np.flatnonzero(posed[frames])
    if len(keep) == 0:
        return np.empty((0, 3), dtype=np.float64), keep
    pts_k: Float64[ndarray, "p 3"] = pts_world[keep]
    frames_k: Int64[ndarray, "p"] = frames[keep]
    # Invert each run of one frame once (preserves np.linalg.inv parity on text-rounded/Sim(3) poses like Harmony4D). The points
    # come frame by frame, so runs are found in O(p); a frame that came back would only be inverted twice, never wrongly.
    starts: Bool[ndarray, "p"] = np.concatenate([[True], frames_k[1:] != frames_k[:-1]])
    run_of: Int64[ndarray, "p"] = np.cumsum(starts) - 1
    cam_T_world_u: Float64[ndarray, "u 4 4"] = np.linalg.inv(world_T_cam[frames_k[starts]])
    pts_cam_k: Float64[ndarray, "p 3"] = np.empty_like(pts_k)
    for lo in range(0, len(pts_k), MOVING_CHUNK_POINTS):  # bounded temporaries: one 3x3 per point of the chunk, not of the episode
        runs: Int64[ndarray, "c"] = run_of[lo : lo + MOVING_CHUNK_POINTS]
        pts_cam_k[lo : lo + MOVING_CHUNK_POINTS] = (
            pts_k[lo : lo + MOVING_CHUNK_POINTS, None, :] @ cam_T_world_u[runs, :3, :3].swapaxes(-1, -2)
        )[:, 0, :] + cam_T_world_u[runs, :3, 3]
    return pts_cam_k, keep


def _project_extracted(
    camera: ProjectionCamera,
    shape: tuple[int, int],
    flat_idx: Int64[ndarray, "m"],
    pts_world: Float64[ndarray, "m 3"],
    frames: Int64[ndarray, "m"],
) -> Float32[ndarray, "t k 2"]:
    """Project pre-extracted finite world points through ``camera`` into ``[t, k, 2]`` float32 pixels."""
    n_frames, n_kpts = shape
    uv_flat: Float32[ndarray, "n 2"] = np.full((n_frames * n_kpts, 2), np.nan, dtype=np.float32)
    if len(flat_idx) == 0:
        return uv_flat.reshape(n_frames, n_kpts, 2)
    pts_cam, keep = _to_camera(camera.pose, pts_world, frames)
    if len(pts_cam) == 0:
        return uv_flat.reshape(n_frames, n_kpts, 2)
    if keep is None:
        uv_flat[flat_idx] = camera.lens.project_cam(pts_cam, frames)
    else:
        uv_flat[flat_idx[keep]] = camera.lens.project_cam(pts_cam, frames[keep])
    return uv_flat.reshape(n_frames, n_kpts, 2)


def project_points(
    camera: ProjectionCamera,
    points: Float32[ndarray, "t k 3"] | Float64[ndarray, "t k 3"],
) -> Float32[ndarray, "t k 2"]:
    """Project ``[t, k, 3]`` points through ``camera`` using only finite points.

    Args:
        camera: Pure camera geometry (static or moving pose + lens).
        points: World- (or rig-) frame 3D points ``[t, k, 3]``; missing entries are NaN.

    Returns:
        ``Float32[ndarray, "t k 2"]`` image pixels (NaN where invalid or out of view).
    """
    n_frames, n_kpts = points.shape[0], points.shape[1]
    if n_frames == 0 or n_kpts == 0:
        return np.full((n_frames, n_kpts, 2), np.nan, dtype=np.float32)
    flat_idx, pts_world, frames = _extract_finite_points(points)
    return _project_extracted(camera, (n_frames, n_kpts), flat_idx, pts_world, frames)


def write_projections_layer(
    recording: rr.RecordingStream,
    targets: Sequence[tuple[str, ProjectionCamera]],
    points: Float32[ndarray, "t 133 3"] | Float64[ndarray, "t 133 3"],
    *,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"] | None,
    confidence: Float32[ndarray, "t 133"] | None,
    describe: bool = True,
    color_range: tuple[float, float] = (0.0, 1.0),
) -> None:
    """Project COCO-133 points through each ``(entity_path, camera)`` target and log them via ``hands.log_projections``.

    Callers log ``/__properties/projections`` once via :func:`dataforge.hands.log_projections_property`.
    """
    if not targets:
        return
    flat_idx, pts_world, frames = _extract_finite_points(points)
    shape: tuple[int, int] = (points.shape[0], points.shape[1])

    def pixels_by_camera() -> Iterator[tuple[str, Float32[ndarray, "t 133 2"]]]:
        for entity_path, camera in targets:
            yield entity_path, _project_extracted(camera, shape, flat_idx, pts_world, frames)

    hands.log_projections(
        recording,
        pixels_by_camera(),
        times_ns=times_ns,
        frame_indices=frame_indices,
        confidence=confidence,
        describe=describe,
        color_range=color_range,
    )
