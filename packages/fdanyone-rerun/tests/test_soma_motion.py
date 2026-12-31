"""SOMA animation -> SMPL-X motion file: what is refused, how frames are taken, and (integration) the round trip."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import torch
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from fdanyone_rerun.soma_motion import (
    MainCamera,
    SomaMotion,
    _axis_angle,
    convert,
    rate_notes,
    read_main_camera,
    read_soma_motion,
    resample,
    soma_joint_names,
)

pytest.importorskip("soma", reason="py-soma-x (the soma-runtime feature)")

FRAMES: int = 150


def _poses(frames: int = FRAMES) -> Float32[ndarray, "frames 77 3"]:
    """A slow squat with the arms going up and the whole body turning once around."""
    names: tuple[str, ...] = soma_joint_names()
    phase: Float64[ndarray, "frames"] = np.linspace(0.0, 1.0, frames)
    bend: Float64[ndarray, "frames"] = np.sin(np.pi * phase)
    poses: Float32[ndarray, "frames 77 3"] = np.zeros((frames, 77, 3), dtype=np.float32)
    poses[:, 0, 1] = 2 * np.pi * phase
    for side in ("Left", "Right"):
        poses[:, names.index(f"{side}Leg"), 0] = -1.6 * bend
        poses[:, names.index(f"{side}Shin"), 0] = 2.0 * bend
        poses[:, names.index(f"{side}Foot"), 0] = -0.4 * bend
        poses[:, names.index(f"{side}Arm"), 2] = (1.2 if side == "Left" else -1.2) * (2.0 * bend - 1.0)
    return poses


def _write(path: Path, **changes: object) -> Path:
    data: dict[str, object] = {
        "poses": _poses(), "transl": np.tile(np.array([[0.1, 0.9, 0.2]], dtype=np.float32), (FRAMES, 1)), "joint_names": np.array(soma_joint_names()),
        "identity_model_type": "soma", "identity_coeffs": np.zeros((1, 128), dtype=np.float32), "rotation_repr": "rotvec", "absolute_pose": False,
        "unit": "meters", "keep_root": False,
    }  # fmt: skip
    data.update(changes)
    np.savez(path, **{name: value for name, value in data.items() if value is not None})  # pyrefly: ignore[bad-argument-type]
    return path


def test_a_soma_file_reads_in_metres_and_without_root(tmp_path: Path) -> None:
    centimetres: SomaMotion = read_soma_motion(_write(tmp_path / "a.npz", unit="centimeters"))
    np.testing.assert_allclose(centimetres.transl[0], [0.001, 0.009, 0.002], atol=1e-7)
    with_root = np.concatenate([np.zeros((FRAMES, 1, 3), dtype=np.float32), _poses()], axis=1)
    rooted: SomaMotion = read_soma_motion(_write(tmp_path / "b.npz", poses=with_root, joint_names=np.array(("Root", *soma_joint_names())), keep_root=True))
    assert np.array_equal(rooted.poses, _poses()) and not rooted.absolute_pose


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"transl": None}, "missing transl"),
        ({"hand_type": "left"}, "hand animation"),
        ({"identity_model_type": "smpl"}, "identity_model_type is 'smpl'"),
        ({"unit": "feet"}, "unit is 'feet'"),
        ({"joint_names": np.array(soma_joint_names()[::-1])}, "not SOMA-X's 77 public joints in order"),
        ({"poses": _poses()[:, :50]}, "do not fit 77 joint_names"),
        ({"rotation_repr": "matrix"}, "do not fit"),
        ({"rotation_repr": "matrix", "poses": np.tile(np.diag([-1.0, 1.0, 1.0]), (FRAMES, 77, 1, 1))}, "scale or mirror"),
        ({"transl": np.zeros((3, 3), dtype=np.float32)}, "transl is"),
        ({"poses": np.full((FRAMES, 77, 3), np.nan, dtype=np.float32)}, "finite"),
        ({"identity_coeffs": np.zeros((1, 45), dtype=np.float32)}, "identity_coeffs is"),
        ({"identity_coeffs": np.arange(FRAMES * 128, dtype=np.float32).reshape(FRAMES, 128)}, "one person keeps one shape"),
        ({"identity_model_type": "mhr", "identity_coeffs": np.zeros((1, 45), dtype=np.float32)}, "missing scale_params"),
    ],
)
def test_a_wrong_soma_file_is_refused_with_its_name(tmp_path: Path, changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        read_soma_motion(_write(tmp_path / "bad.npz", **changes))
    assert "bad.npz" in str(error.value)


def test_a_wrong_camera_is_refused(tmp_path: Path) -> None:
    path: Path = tmp_path / "camera.json"
    path.write_text(json.dumps({"K": [np.eye(3).tolist()]}))
    with pytest.raises(ValueError, match=r"camera\.json.*cam_T_world"):
        read_main_camera(path)


def test_frames_are_resampled_only_between_source_frames(tmp_path: Path) -> None:
    motion: SomaMotion = read_soma_motion(_write(tmp_path / "a.npz"))
    every_second, between = resample(motion, np.arange(0.0, 100.0, 2.0))
    assert not between and np.array_equal(every_second.poses, motion.poses[:100:2])
    halves, between = resample(motion, np.arange(50) + 0.5)
    assert between
    turn = Rotation.from_rotvec(halves.poses[:, 0]) * Rotation.from_rotvec(motion.poses[:50, 0]).inv()
    np.testing.assert_allclose(turn.magnitude(), np.pi / (FRAMES - 1), atol=1e-4)  # half of one source step


@pytest.mark.parametrize(("fps", "start_time"), [(60, 0.0), (30, 2.0), (30, -0.5)])
def test_a_motion_that_does_not_cover_the_clip_is_refused_after_both_lengths_are_said(tmp_path: Path, fps: int, start_time: float) -> None:
    said: list[str] = []
    camera = MainCamera(K=np.eye(3)[None], cam_T_world=np.eye(4)[None])
    missing: Path = tmp_path / "no-models"  # the check comes before any model is read
    with pytest.raises(ValueError, match="does not cover the clip"):
        convert(
            read_soma_motion(_write(tmp_path / "a.npz")), camera, source_fps=Fraction(fps), clip_fps=Fraction(30), start_time=start_time,
            gvhmr_root=missing, regressor=missing, device="cpu", report=said.append,
        )  # fmt: skip
    assert f"{FRAMES} frames at {fps} frames/s = 0.00 to {(FRAMES - 1) / fps:.2f} s" in said[0]
    assert f"{start_time:.2f} to {start_time + 4:.2f} s of the main video" in said[1]


def test_an_assumed_or_unlikely_rate_is_said() -> None:
    assert rate_notes(300, Fraction(60), 5.0, assumed=False) == []
    (assumed,) = rate_notes(150, Fraction(30), 5.0, assumed=True)
    assert "30 frames/s is ASSUMED" in assumed and "--source-fps" in assumed
    _, unlikely = rate_notes(300, Fraction(30), 5.0, assumed=True)
    assert "10.00 s" in unlikely and "5.00 s" in unlikely and "60.00 frames/s" in unlikely


def test_rotation_vectors_do_not_jump_through_a_full_turn() -> None:
    angles: Float64[ndarray, "frames"] = np.linspace(0.0, 2 * np.pi - 0.05, 80)
    matrices = Rotation.from_rotvec(np.stack([np.zeros(80), angles, np.zeros(80)], axis=1)).as_matrix()[:, None]
    vectors = _axis_angle(matrices)
    assert np.linalg.norm(np.diff(vectors, axis=0), axis=2).max() < 0.1
    np.testing.assert_allclose(Rotation.from_rotvec(vectors[:, 0]).as_matrix(), matrices[:, 0], atol=1e-9)


@pytest.mark.integration
def test_a_known_soma_motion_converts_and_the_pipelines_body_agrees(tmp_path: Path) -> None:
    """A squat, arms up, a full turn: the file's parameters, posed by the pipeline's own SMPL-X, land on SOMA's mesh, in a
    world whose up is not +Y; and the camera still sees the body where it was."""
    from fdanyone.assets import MHR70_REGRESSOR
    from fdanyone.download import create_classic_gvhmr_links
    from fdanyone.skeleton.pipeline import _gvhmr_geometry_context
    from fdanyone_rerun.assets import gvhmr_root, model_dir

    models: Path = model_dir()
    if not torch.cuda.is_available() or not (models / MHR70_REGRESSOR).is_file():
        pytest.skip("needs a CUDA GPU and the weights: pixi run -e fdanyone-rerun-dev _fdanyone-download")
    root: Path = gvhmr_root(models)
    create_classic_gvhmr_links(str(models), str(root))
    tilt: Rotation = Rotation.from_euler("x", 20, degrees=True)
    cam_T_world: Float64[ndarray, "1 4 4"] = np.eye(4)[None].copy()
    cam_T_world[0, :3, :3] = np.diag([1.0, -1.0, -1.0])
    cam_T_world[0, :3, 3] = [0.0, 1.0, 4.0]
    camera = MainCamera(K=np.array([[[1000.0, 0, 540], [0, 1000.0, 960], [0, 0, 1]]]), cam_T_world=cam_T_world, up=tilt.apply([0.0, 1.0, 0.0]))
    result = convert(
        read_soma_motion(_write(tmp_path / "a.npz")), camera, source_fps=Fraction(30), clip_fps=Fraction(30), gvhmr_root=root, regressor=models / MHR70_REGRESSOR
    )
    assert "taken as they are" in result.resampled
    assert result.keypoints.mean < 15.0 and result.vertices["body"].mean < 15.0
    assert result.jitter_mm[1] < result.jitter_mm[0] * 1.2 + 0.1
    with _gvhmr_geometry_context(root):
        from hmr4d.utils.smplx_utils import make_smplx  # pyrefly: ignore[missing-import]

        with torch.inference_mode():
            posed: ndarray = make_smplx("supermotion")(**result.file.world.tensors()).vertices.numpy()
    distance = np.linalg.norm(posed - result.target_vertices, axis=2)
    assert abs(float(distance.mean()) - 1e-3 * _all_mean(result.vertices)) < 0.02, "the pipeline's body is the body the converter scored"
    seen_T = result.file.cam_T_world
    assert seen_T is not None
    untilted = tilt.inv().as_matrix()
    np.testing.assert_allclose(seen_T[0, :3, :3] @ untilted, cam_T_world[0, :3, :3], atol=1e-5)


def _all_mean(vertices: dict) -> float:
    return float(vertices["body"].mean)
