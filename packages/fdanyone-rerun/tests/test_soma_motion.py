"""SOMA animation -> SMPL-X motion file: what is refused, how frames are taken, and (integration) the round trip."""

import json
import zipfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
import torch
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from fdanyone.errors import ConfigurationError
from fdanyone_rerun.apis.soma_motion import Config, main
from fdanyone_rerun.soma_motion import (
    ClipPictures,
    MainCamera,
    SomaMotion,
    _axis_angle,
    _check_fit,
    _rows_at,
    _SmplxBody,
    clip_pictures,
    convert,
    rate_notes,
    read_main_camera,
    read_soma_motion,
    resample,
    soma_assets,
    soma_joint_names,
)

save_soma_npz = pytest.importorskip("soma.io", reason="py-soma-x (the soma-runtime feature)").save_soma_npz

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


def _write(path: Path, poses: ndarray | None = None, **changes: object) -> Path:
    """A file from SOMA-X's own writer; ``changes`` replace its arrays, or take one out (None)."""
    rooted: Float32[ndarray, "frames 78 3"] = np.concatenate([np.zeros((FRAMES, 1, 3), dtype=np.float32), _poses()], axis=1)
    gone: list[str] = [name for name, value in changes.items() if value is None]
    save_soma_npz(
        path, rooted, np.tile(np.array([[0.1, 0.9, 0.2]], dtype=np.float32), (FRAMES, 1)), joint_names=("Root", *soma_joint_names()),
        identity_model_type="soma", identity_coeffs=np.zeros((1, 128), dtype=np.float32),
        extra_arrays={"absolute_pose": False} | ({} if poses is None else {"poses": poses}) | {name: value for name, value in changes.items() if value is not None},
    )  # fmt: skip
    if gone:
        with zipfile.ZipFile(path) as whole:
            kept: dict[str, bytes] = {name: whole.read(name) for name in whole.namelist() if name.removesuffix(".npy") not in gone}
        with zipfile.ZipFile(path, "w") as part:
            for name, data in kept.items():
                part.writestr(name, data)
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
        ({"identity_coeffs": np.zeros((1, 128, 1), dtype=np.float32)}, "identity_coeffs is"),
        ({"identity_coeffs": np.arange(FRAMES * 128, dtype=np.float32).reshape(FRAMES, 128)}, "one person keeps one shape"),
        ({"identity_model_type": "mhr", "identity_coeffs": np.zeros((1, 45), dtype=np.float32)}, "missing scale_params"),
        ({"rotation_repr": "euler"}, "rotation_repr is 'euler'"),
        ({"absolute_pose": "yes"}, "absolute_pose is"),
        ({"global_scale": np.float32(0.0)}, "global_scale is"),
        ({"global_scale": np.float32("nan")}, "global_scale is"),
        ({"identity_model_type": "smplx", "identity_coeffs": np.zeros((1, 10), dtype=np.float32), "scale_params": np.ones((1, 68), dtype=np.float32)}, "scale_params"),
        ({"bone_length_flexibles": np.full((1, 6), 0.1, dtype=np.float32)}, "bone_length_flexibles"),
    ],
)
def test_a_wrong_soma_file_is_refused_with_its_name(tmp_path: Path, changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message) as error:
        read_soma_motion(_write(tmp_path / "bad.npz", **changes))
    assert "bad.npz" in str(error.value)


@pytest.mark.parametrize("name", ["soma.npz", "camera.json", "front.mp4"])
def test_the_converter_never_overwrites_an_input(tmp_path: Path, name: str) -> None:
    inputs: list[Path] = [tmp_path / part for part in ("soma.npz", "camera.json", "front.mp4")]
    for path in inputs:
        path.write_bytes(b"mine")
    link: Path = tmp_path / "motion.json"
    link.symlink_to(tmp_path / name)
    for output in (tmp_path / name, link):
        with pytest.raises(ConfigurationError, match="overwrite the input"):
            main(Config(soma=inputs[0], camera=inputs[1], video=inputs[2], output=output))
    assert all(path.read_bytes() == b"mine" for path in inputs)


def test_a_turned_root_is_refused_and_a_number_reads_as_the_truth_value_soma_x_gives_it(tmp_path: Path) -> None:
    turned: Float32[ndarray, "frames 78 3"] = np.concatenate([np.full((FRAMES, 1, 3), 0.5, dtype=np.float32), _poses()], axis=1)
    with pytest.raises(ValueError, match="Root is not the identity"):
        read_soma_motion(_write(tmp_path / "a.npz", poses=turned, joint_names=np.array(("Root", *soma_joint_names())), keep_root=True))
    assert read_soma_motion(_write(tmp_path / "b.npz", absolute_pose=np.array(1))).absolute_pose


@pytest.mark.parametrize(
    ("K", "turn", "shift", "message"),
    [
        ([[1000, 1000, 540], [1000, 1000, 960], [0, 0, 1]], np.eye(3), 0.0, "K is not a pinhole"),
        ([[1000, 0, np.nan], [0, 1000, 960], [0, 0, 1]], np.eye(3), 0.0, "K is not a pinhole"),
        (np.diag([1000, 1000, 1]), np.diag([-1.0, 1.0, 1.0]), 0.0, "cam_T_world is not a rigid"),
        (np.diag([1000, 1000, 1]), 2 * np.eye(3), 0.0, "cam_T_world is not a rigid"),
        (np.diag([1000, 1000, 1]), np.eye(3), np.inf, "cam_T_world is not a rigid"),
    ],
)
def test_a_camera_that_is_none_is_refused_before_the_fit(K: object, turn: Float64[ndarray, "3 3"], shift: float, message: str) -> None:
    cam_T_world: Float64[ndarray, "1 4 4"] = np.eye(4)[None].copy()
    cam_T_world[0, :3, :3], cam_T_world[0, 0, 3] = turn, shift
    with pytest.raises(ValueError, match=message):
        MainCamera(K=np.array(K, dtype=np.float64)[None], cam_T_world=cam_T_world)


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


@pytest.mark.parametrize("fps", [0, -30])
def test_a_rate_that_is_not_positive_is_refused(tmp_path: Path, fps: int) -> None:
    camera = MainCamera(K=np.eye(3)[None], cam_T_world=np.eye(4)[None])
    with pytest.raises(ValueError, match="must be positive"):
        convert(read_soma_motion(_write(tmp_path / "a.npz")), camera, source_fps=Fraction(fps), clip_fps=Fraction(30), gvhmr_root=tmp_path, regressor=tmp_path)


def test_the_body_and_the_camera_are_taken_at_the_pictures_the_run_takes(tmp_path: Path) -> None:
    """Half a frame into a 30 frames/s video the run takes the earlier picture of each tie; so do the motion and a moving camera."""
    video: Path = tmp_path / "video.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
        for _ in range(140):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")))
        container.mux(stream.encode())
    pictures: ClipPictures = clip_pictures(video, start_time=0.05)
    assert pictures.fps == 30 and abs(pictures.video_seconds - 140 / 30) < 1e-6
    at: Float64[ndarray, "frames"] = pictures.times * 30
    np.testing.assert_allclose(at, np.arange(121) + 1, atol=1e-3)
    rows: Float64[ndarray, "n 1"] = np.arange(150.0)[:, None]
    assert np.array_equal(_rows_at(rows, 150, at, "K")[:, 0], np.arange(121) + 1)
    assert np.array_equal(_rows_at(rows, 150, np.arange(5) + 0.5, "K")[:, 0], np.arange(5))  # a tie takes the earlier row, as the video


def test_one_broken_frame_is_not_hidden_by_the_mean() -> None:
    errors_mm: Float64[ndarray, "frames"] = np.full(121, 10.0)
    _check_fit(errors_mm)
    for broken in (1000.0, np.nan):
        errors_mm[7] = broken
        with pytest.raises(ValueError, match="clip frame 7"):
            _check_fit(errors_mm)


def test_an_assumed_or_unlikely_rate_is_said() -> None:
    assert rate_notes(300, Fraction(60), 5.0, assumed=False) == []
    (assumed,) = rate_notes(150, Fraction(30), 5.0, assumed=True)
    assert "30 frames/s is ASSUMED" in assumed and "--source-fps" in assumed
    _, unlikely = rate_notes(300, Fraction(30), 5.0, assumed=True)
    assert "10.00 s" in unlikely and "5.00 s" in unlikely and "60.00 frames/s" in unlikely


def test_rotation_vectors_do_not_jump_through_a_full_turn() -> None:
    angles: Float64[ndarray, "frames"] = np.linspace(0.0, 6 * np.pi, 241)  # three whole turns, through the identity
    matrices = Rotation.from_rotvec(np.stack([np.zeros(241), angles, np.zeros(241)], axis=1)).as_matrix()[:, None]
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
    with np.load(soma_assets() / "SOMA_neutral.npz", allow_pickle=False) as rig:
        assert tuple(map(str, rig["t_pose_world__v0.2.0__joint_names"])) == ("Root", *soma_joint_names())
    world = result.file.world
    vectors: Float32[ndarray, "frames 22 3"] = np.concatenate([world.global_orient, world.body_pose], axis=1).reshape(-1, 22, 3)
    rotations = torch.from_numpy(Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)).float()
    with _gvhmr_geometry_context(root), torch.inference_mode():
        from hmr4d.utils.smplx_utils import make_smplx  # pyrefly: ignore[missing-import]

        pipelines = make_smplx("supermotion")(**world.tensors()).vertices
        converters = _SmplxBody(root, torch.device("cpu")).vertices(torch.from_numpy(world.betas[0].copy()), rotations, torch.from_numpy(world.transl.copy()))
    assert float((pipelines - converters).norm(dim=-1).max()) < 1e-4, "the converter scores the very body the pipeline poses"
    seen_T = result.file.cam_T_world
    assert seen_T is not None
    untilted = tilt.inv().as_matrix()
    np.testing.assert_allclose(seen_T[0, :3, :3] @ untilted, cam_T_world[0, :3, :3], atol=1e-5)
