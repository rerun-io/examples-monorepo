"""External body motion: the file round-trips bit for bit, the world body lands where the camera sees it, bad files are refused."""

import dataclasses
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float32
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde.json import to_json

from fdanyone.errors import ConfigurationError, FourDAnyoneError
from fdanyone.motion.result import MotionResult
from fdanyone_rerun.body_motion import BodyMotionFile, SmplxTrack, camera_track, read_body_motion, write_body_motion
from fdanyone_rerun.core import RunConfig

FRAMES: int = 121


def _track(seed: int) -> SmplxTrack:
    rng = np.random.default_rng(seed)

    def rows(width: int) -> Float32[ndarray, "frames width"]:
        return rng.normal(size=(FRAMES, width)).astype(np.float32)

    return SmplxTrack(betas=rows(10), body_pose=rows(63), global_orient=rows(3), transl=rows(3))


def _intrinsics() -> Float32[ndarray, "frames 3 3"]:
    return np.tile(np.array([[1000.1, 0, 540], [0, 1000.1, 960], [0, 0, 1]], dtype=np.float32), (FRAMES, 1, 1))


def _poses(seed: int = 0) -> Float32[ndarray, "frames 4 4"]:
    poses: Float32[ndarray, "frames 4 4"] = np.tile(np.eye(4, dtype=np.float32), (FRAMES, 1, 1))
    poses[:, :3, :3] = Rotation.random(FRAMES, random_state=seed).as_matrix()
    poses[:, :3, 3] = np.random.default_rng(seed).normal(size=(FRAMES, 3))
    return poses


def _file() -> BodyMotionFile:
    return BodyMotionFile(format="fdanyone.smplx-motion.v1", fps="30/1", world=_track(0), camera_K=_intrinsics(), cam_T_world=_poses())


def _motion(world: SmplxTrack, camera: SmplxTrack, method: str = "GVHMR") -> MotionResult:
    return MotionResult(
        gvhmr_revision="0" * 40, fps=Fraction(30000, 1001), frame_timestamps_sec=(), source_frame_indices=(), source_pts=(),
        source_size_bytes=1, source_mtime_ns=1, image_height=1920, image_width=1080, smpl_params_global=world.tensors(),
        smpl_params_incam=camera.tensors(), K_fullimg=torch.from_numpy(_intrinsics()), observed_keypoints_2d=torch.full((FRAMES, 17, 3), 0.1), method=method,
    )  # fmt: skip


def test_a_runs_own_motion_survives_the_file_bit_for_bit(tmp_path: Path) -> None:
    world: SmplxTrack = _track(1)
    camera: SmplxTrack = dataclasses.replace(world, global_orient=_track(2).global_orient, transl=_track(2).transl)
    motion: MotionResult = _motion(world, camera)
    write_body_motion(motion, tmp_path / "motion.json")
    read = read_body_motion(tmp_path / "motion.json")
    assert (read.fps, read.source) == ("30000/1001", "GVHMR")
    assert read.camera is not None and read.keypoints_2d is not None
    for field in dataclasses.fields(SmplxTrack):
        assert np.array_equal(getattr(read.world, field.name), getattr(world, field.name))
        assert np.array_equal(getattr(read.camera, field.name), getattr(camera, field.name))
    assert np.array_equal(read.camera_K, _intrinsics()) and np.array_equal(read.keypoints_2d, motion.observed_keypoints_2d.numpy())


def test_the_world_body_lands_where_the_camera_sees_it() -> None:
    """SMPL-X places a body point as ``R(orient) (v - pelvis) + pelvis + transl``: posed in the camera, or posed in the
    world and moved by the extrinsics, a point is the same."""
    world, cam_T_world = _track(3), _poses(4)
    rng = np.random.default_rng(5)
    pelvis, point = rng.normal(size=(FRAMES, 3)), rng.normal(size=(FRAMES, 3))

    def posed(track: SmplxTrack) -> ndarray:
        return Rotation.from_rotvec(track.global_orient).apply(point - pelvis) + pelvis + track.transl

    expected = np.einsum("fij,fj->fi", cam_T_world[:, :3, :3], posed(world)) + cam_T_world[:, :3, 3]
    np.testing.assert_allclose(posed(camera_track(world, cam_T_world, pelvis)), expected, atol=1e-5)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "smplx"}, "fdanyone.smplx-motion.v1"),
        ({"cam_T_world": None}, "exactly one of camera"),
        ({"fps": "0/1"}, "fps must be positive"),
        ({"extra": 1}, "extra"),
        ({"cam_T_world": None, "camera": json.loads(to_json(_track(9)))}, "two different bodies"),
        ({"camera_K": _intrinsics()[:5].tolist()}, "camera_K has 5 frames"),
        ({"cam_T_world": (_poses() * 2).tolist()}, "rigid transform"),
        ({"cam_T_world": _poses()[:, :3].tolist()}, "cam_T_world"),
        ({"camera_K": np.zeros((FRAMES, 3, 3)).tolist()}, "pinhole"),
        ({"keypoints_2d": [[[None, 0.0, 0.0]] * 17] * FRAMES}, "keypoints_2d has non-finite"),
    ],
)
def test_a_wrong_file_is_refused_with_its_name_and_the_field(tmp_path: Path, change: dict, message: str) -> None:
    path: Path = tmp_path / "bad.json"
    path.write_text(json.dumps({**json.loads(to_json(_file())), **change}))
    with pytest.raises(ValueError, match=message) as error:
        read_body_motion(path)
    assert "bad.json" in str(error.value)


def test_a_run_refuses_a_missing_motion_file_when_configured(tmp_path: Path) -> None:
    with pytest.raises((ValueError, FourDAnyoneError), match="missing.json"):
        RunConfig(motion=tmp_path / "missing.json")


def test_a_retry_tells_another_motion_from_the_saved_one() -> None:
    world: SmplxTrack = _track(1)
    saved: MotionResult = _motion(world, world, "external: lab")
    assert saved.same_body(_motion(world, world, "external: lab"))
    assert not saved.same_body(_motion(_track(2), world, "external: lab"))
    assert not saved.same_body(_motion(world, world))


def test_saving_the_motion_never_overwrites_an_input(tmp_path: Path) -> None:
    video, link = tmp_path / "front.mp4", tmp_path / "motion.json"
    video.write_bytes(b"video")
    link.symlink_to(video)
    for target in (video, link):
        with pytest.raises(ConfigurationError, match="overwrite the input"):
            RunConfig(video=video, save_motion=target)
