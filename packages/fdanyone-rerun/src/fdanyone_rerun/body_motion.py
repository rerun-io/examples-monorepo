"""An external body motion: SMPL-X parameters fitted elsewhere, used instead of the run's own GVHMR estimate.

The file (JSON, :class:`BodyMotionFile`) becomes the same :class:`fdanyone.motion.result.MotionResult` GVHMR gives, so
the skeletons, the framing and the 4D person take it as they take GVHMR's. :func:`write_body_motion` writes a run's own
motion in this format (``--run.save-motion``); fed back in, it gives the same body bit for bit.
"""

import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import torch
from jaxtyping import Float, Float32, Float64
from numpy import ndarray
from serde import SerdeError, serde
from serde.json import from_json, to_json
from simplecv.catalog_layers import atomic_write

from fdanyone.errors import ConfigurationError
from fdanyone.motion.result import SMPL_PARAMETER_NAMES, MotionResult
from fdanyone.video import CanonicalClip

MotionFormat: TypeAlias = Literal["fdanyone.smplx-motion.v1"]
MAX_DEPTH_M: float = 100.0
"""A pelvis farther from the camera than this is not in metres."""
ROTATION_TOLERANCE: float = 1e-3
"""Largest entry of ``R R^T - I`` a pose may have."""
BODY_TOLERANCE: float = 1e-4
"""Largest gap between the pose and shape of a file's two tracks (GVHMR writes the same values into both)."""


def check_pinhole(K: Float[ndarray, "n 3 3"], name: str) -> None:
    """Refuse intrinsics that are not finite pinhole matrices."""
    if not (np.isfinite(K).all() and (K[:, [0, 1], [0, 1]] > 0).all() and np.allclose(K[:, 1, 0], 0) and np.allclose(K[:, 2], [0, 0, 1])):
        raise ValueError(f"{name} is not a pinhole matrix (finite, positive focal lengths, zero below the diagonal, last row 0 0 1)")


def check_rigid(transform: Float[ndarray, "n 4 4"], name: str) -> None:
    """Refuse extrinsics that are not finite rigid transforms."""
    rotation: Float[ndarray, "n 3 3"] = transform[:, :3, :3]
    if not (
        np.isfinite(transform).all()
        and np.abs(rotation @ rotation.transpose(0, 2, 1) - np.eye(3)).max() < ROTATION_TOLERANCE
        and (np.linalg.det(rotation) > 0).all()
        and np.allclose(transform[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError(f"{name} is not a rigid transform (finite, rotation without scale or mirror, last row 0 0 0 1)")


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class SmplxTrack:
    """SMPL-X (neutral, 10 betas) body parameters, one row per frame. Hands, jaw, eyes and expression stay at the
    model's mean. The model turns the body about its pelvis, as the ``smplx`` package does: ``transl`` is added after."""

    betas: Float32[ndarray, "frames 10"]
    """Shape coefficients."""
    body_pose: Float32[ndarray, "frames 63"]
    """Axis-angle of body joints 1-21 relative to their parents, radians."""
    global_orient: Float32[ndarray, "frames 3"]
    """Axis-angle of the pelvis, radians."""
    transl: Float32[ndarray, "frames 3"]
    """Translation, metres."""

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            values: ndarray = getattr(self, field.name)
            if len(values) != len(self.betas):
                raise ValueError(f"{field.name} has {len(values)} frames, betas {len(self.betas)}")
            if not np.isfinite(values).all():
                raise ValueError(f"{field.name} has non-finite values")

    def tensors(self) -> dict[str, torch.Tensor]:
        """The parameters by name, as GVHMR's result holds them."""
        return {name: torch.from_numpy(np.array(getattr(self, name))) for name in SMPL_PARAMETER_NAMES}


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class BodyMotionFile:
    """One person's motion over the run's clip. Frame ``k`` is the main video at ``start_time + k / fps``."""

    format: MotionFormat
    """Always ``fdanyone.smplx-motion.v1``."""
    fps: str
    """Frame rate, ``num/den``; it must be the run's clip rate."""
    world: SmplxTrack
    """The body in a fixed world: metres, +Y up (gravity along -Y). Origin and heading are free: the run puts the person's
    first frame on the ground at the origin, facing the front view."""
    camera_K: Float32[ndarray, "frames 3 3"]
    """The main video's pinhole intrinsics, pixels of the upright full frame."""
    camera: SmplxTrack | None = None
    """The same body in the main camera (OpenCV axes: x right, y down, z forward; metres). This or ``cam_T_world``."""
    cam_T_world: Float32[ndarray, "frames 4 4"] | None = None
    """The main camera's extrinsics: a world point to OpenCV camera axes, metres. This or ``camera``."""
    keypoints_2d: Float32[ndarray, "frames 17 3"] | None = None
    """COCO-17 keypoints seen in the main video, ``x y score``, pixels. None: the body's own, projected."""
    source: str = "external"
    """What fitted the motion; the run records it."""

    def __post_init__(self) -> None:
        if (self.camera is None) == (self.cam_T_world is None):
            raise ValueError("give exactly one of camera (the body in the main camera) and cam_T_world (that camera's extrinsics)")
        if Fraction(self.fps) <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        frames: int = len(self.world.betas)
        if self.camera is not None and len(self.camera.betas) == frames:
            for name in ("betas", "body_pose"):
                gap: float = float(np.abs(getattr(self.camera, name) - getattr(self.world, name)).max())
                if gap > BODY_TOLERANCE:
                    raise ValueError(f"camera and world are two different bodies: their {name} differ by up to {gap:.3g} (only global_orient and transl may differ)")
        lengths: dict[str, int] = {"camera_K": len(self.camera_K)}
        if self.camera is not None:
            lengths["camera"] = len(self.camera.betas)
        if self.keypoints_2d is not None:
            lengths["keypoints_2d"] = len(self.keypoints_2d)
        if self.cam_T_world is not None:
            lengths["cam_T_world"] = len(self.cam_T_world)
            check_rigid(self.cam_T_world, "cam_T_world")
        if self.keypoints_2d is not None and not np.isfinite(self.keypoints_2d).all():
            raise ValueError("keypoints_2d has non-finite values")
        for name, count in lengths.items():
            if count != frames:
                raise ValueError(f"{name} has {count} frames, world {frames}")
        check_pinhole(self.camera_K, "camera_K")


def read_body_motion(path: Path) -> BodyMotionFile:
    """Read a motion file.

    Raises:
        ValueError: When the file is not in the format; the message names the file and the field.
    """
    try:
        return from_json(BodyMotionFile, path.read_text(encoding="utf-8"))
    except (OSError, SerdeError, json.JSONDecodeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"{path}: not a body motion file: {error}") from error


def refuse_overwriting(output: Path, inputs: Iterable[Path]) -> None:
    """Refuse an output path that is one of the run's inputs, also through a link."""
    for path in inputs:
        if output.exists() and path.exists() and output.samefile(path):
            raise ConfigurationError(f"{output} would overwrite the input {path}.")


def save_body_motion(file: BodyMotionFile, path: Path) -> None:
    """Write a motion file; an interrupted write leaves what was there."""
    with atomic_write(path) as temp:
        temp.write_text(to_json(file), encoding="utf-8")


def write_body_motion(motion: MotionResult, path: Path) -> None:
    """Write a run's motion (``<run directory>/gvhmr``, :meth:`MotionResult.load`) as a motion file."""

    def track(parameters: dict[str, torch.Tensor]) -> SmplxTrack:
        return SmplxTrack(**{name: parameters[name].float().numpy() for name in SMPL_PARAMETER_NAMES})

    file = BodyMotionFile(
        format="fdanyone.smplx-motion.v1",
        fps=f"{motion.fps.numerator}/{motion.fps.denominator}",
        world=track(motion.smpl_params_global),
        camera_K=motion.K_fullimg.float().numpy(),
        camera=track(motion.smpl_params_incam),
        keypoints_2d=motion.observed_keypoints_2d.float().numpy(),
        source=motion.method,
    )
    save_body_motion(file, path)


def camera_track(world: SmplxTrack, cam_T_world: Float32[ndarray, "frames 4 4"], pelvis: Float64[ndarray, "frames 3"]) -> SmplxTrack:
    """The world body moved into the camera. ``pelvis``: the unposed pelvis of each frame's shape. SMPL-X turns the body
    about it, so ``R (p + t) + c`` must equal ``p + t'``."""
    from scipy.spatial.transform import Rotation

    turn: Rotation = Rotation.from_matrix(cam_T_world[:, :3, :3].astype(np.float64))
    placed: Float64[ndarray, "frames 3"] = turn.apply(pelvis + world.transl) + cam_T_world[:, :3, 3]
    return SmplxTrack(
        betas=world.betas,
        body_pose=world.body_pose,
        global_orient=(turn * Rotation.from_rotvec(world.global_orient.astype(np.float64))).as_rotvec().astype(np.float32),
        transl=(placed - pelvis).astype(np.float32),
    )


def motion_for_clip(file: BodyMotionFile, clip: CanonicalClip, gvhmr_root: Path, regressor: Path, revision: str) -> MotionResult:
    """The motion file as the pipeline's motion on ``clip``.

    Args:
        file: The external motion.
        clip: The run's 121-frame clip of the main video.
        gvhmr_root: GVHMR's tree (its SMPL-X model and body code).
        regressor: The MHR70 keypoint regressor.
        revision: GVHMR's revision: the body code the pipeline poses the motion with.

    Raises:
        ValueError: When the motion does not fit the clip or its camera.
    """
    from fdanyone.skeleton.pipeline import _body_geometry, rest_pelvis

    frames: int = len(clip.frames)
    if Fraction(file.fps) != clip.fps:
        raise ValueError(f"the body motion runs at {file.fps} frames/s, the clip at {clip.fps.numerator}/{clip.fps.denominator}: resample the motion")
    if len(file.world.betas) != frames:
        raise ValueError(f"the body motion has {len(file.world.betas)} frames, the clip {frames} (frame k at start_time + k / fps)")
    pelvis: Float64[ndarray, "frames 3"] = rest_pelvis((file.camera or file.world).betas, gvhmr_root)
    if file.camera is not None:
        camera: SmplxTrack = file.camera
    else:
        assert file.cam_T_world is not None, "BodyMotionFile has a camera or cam_T_world"
        camera = camera_track(file.world, file.cam_T_world, pelvis)
    seen: Float64[ndarray, "frames 3"] = pelvis + camera.transl
    if not ((seen[:, 2] > 0).all() and (seen[:, 2] < MAX_DEPTH_M).all()):
        raise ValueError(
            f"the body is {seen[:, 2].min():.2f} to {seen[:, 2].max():.2f} m in front of the main camera; expected 0 to {MAX_DEPTH_M:.0f}: "
            "check metres, the OpenCV camera axes (z forward) and the direction of cam_T_world"
        )
    pixels: Float64[ndarray, "frames 3"] = np.einsum("fij,fj->fi", file.camera_K.astype(np.float64), seen)
    middle: Float64[ndarray, "frames 2"] = pixels[:, :2] / pixels[:, 2:] / [clip.width, clip.height]
    # The pelvis of an upper-body clip may lie below the frame, but never a whole frame away for the whole clip.
    if not ((middle > -1.0) & (middle < 2.0)).all(axis=1).any():
        raise ValueError(f"the body never projects near the {clip.width}x{clip.height} main video: check camera_K (pixels of the full frame) and the camera")
    motion = MotionResult(
        gvhmr_revision=revision,
        fps=clip.fps,
        frame_timestamps_sec=tuple(float(frame.canonical_timestamp) for frame in clip.frames),
        source_frame_indices=tuple(frame.source_index for frame in clip.frames),
        source_pts=tuple(frame.source_pts for frame in clip.frames),
        source_size_bytes=clip.source_size_bytes,
        source_mtime_ns=clip.source_mtime_ns,
        image_height=clip.height,
        image_width=clip.width,
        smpl_params_global=file.world.tensors(),
        smpl_params_incam=camera.tensors(),
        K_fullimg=torch.from_numpy(np.array(file.camera_K)),
        observed_keypoints_2d=torch.zeros((frames, 17, 3)) if file.keypoints_2d is None else torch.from_numpy(np.array(file.keypoints_2d)),
        method=f"external: {file.source}",
    )
    if file.keypoints_2d is None:
        geometry = _body_geometry(motion, regressor, gvhmr_root, str(clip.pixels.device))
        motion = dataclasses.replace(motion, observed_keypoints_2d=torch.from_numpy(_projected_coco(geometry.keypoints_incam, file.camera_K)))
    motion.validate(expected_frames=frames)
    return motion


def _projected_coco(keypoints: Float32[ndarray, "frames 70 3"], K: Float32[ndarray, "frames 3 3"]) -> Float32[ndarray, "frames 17 3"]:
    """The body's COCO-17 joints in the main video, score 1 in front of the camera."""
    from fdanyone.geometry.framing import COCO_NAMES
    from fdanyone.skeleton.keypoints import KEYPOINT_NAMES

    names: list[str] = [str(name).strip().lower().replace("_", "-") for name in KEYPOINT_NAMES]
    points: Float32[ndarray, "frames 17 3"] = keypoints[:, [names.index(name) for name in COCO_NAMES]]
    projected: Float32[ndarray, "frames 17 3"] = np.einsum("fij,fkj->fki", K, points)
    front: ndarray = projected[..., 2:] > 1e-6
    return np.concatenate([np.where(front, projected[..., :2] / np.maximum(projected[..., 2:], 1e-6), 0.0), front], axis=2).astype(np.float32)
