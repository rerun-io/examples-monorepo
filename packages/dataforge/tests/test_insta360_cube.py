"""The six-face cubemap of an Insta360 frameset: face geometry, the seam, the joined tables through the Rust Mei model."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import av
import insta360_io
import numpy as np
import pytest
from jaxtyping import Float64, Int64, UInt8
from numpy import ndarray

if TYPE_CHECKING:
    from torch import Tensor

LENS: int = 384
"""Synthetic lens image size: a fifth of the X4 Air's 1920."""
FACE: int = 160
"""Face size of the synthetic tests."""
XI: float = 2.315
"""An X4 Air lens's xi."""
FOCAL: float = 1835.37 * LENS / 1920
"""An X4 Air lens's focal at the synthetic lens size."""
HALF_FIELD: float = np.deg2rad(100.0)
"""The X4 Air's half field."""


def camera() -> insta360_io.MeiCamera:
    """A distortion-free Mei lens shaped like an X4 Air lens, so its inverse is closed form."""
    centre: float = (LENS - 1) / 2.0
    return insta360_io.MeiCamera("mei_v6", FOCAL, FOCAL, centre, centre, [XI, HALF_FIELD] + [0.0] * 13)


def unproject(u: Float64[ndarray, "h w"], v: Float64[ndarray, "h w"]) -> Float64[ndarray, "h w 3"]:
    """Unit rays of lens pixels for ``camera()`` (the Mei inverse without distortion)."""
    centre: float = (LENS - 1) / 2.0
    mx, my = (u - centre) / FOCAL, (v - centre) / FOCAL
    r2: Float64[ndarray, "h w"] = mx * mx + my * my
    factor: Float64[ndarray, "h w"] = (XI + np.sqrt(np.maximum(1.0 + (1.0 - XI * XI) * r2, 0.0))) / (1.0 + r2)
    return np.stack([factor * mx, factor * my, factor - XI], axis=-1)


def colour(rays: Float64[ndarray, "... 3"]) -> Float64[ndarray, "... 3"]:
    """A smooth colour per direction: ``127.5 + 120 d`` per channel of the unit direction."""
    unit: Float64[ndarray, "... 3"] = rays / np.linalg.norm(rays, axis=-1, keepdims=True)
    return 127.5 + 120.0 * unit


LENS1_FROM_LENS0: Float64[ndarray, "3 3"] = np.diag([-1.0, 1.0, -1.0]) @ np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(0.01), -np.sin(0.01)], [0.0, np.sin(0.01), np.cos(0.01)]]
)
"""Lens 1 looks the other way (half a turn about y), tilted 0.6 deg so the rotation path is exercised."""


def test_the_default_face_size_is_800_at_1920_and_a_face_size_must_be_a_multiple_of_32() -> None:
    from dataforge.dual_fisheye_cube import cube_faces, default_face_size

    assert default_face_size(1920) == 800
    assert default_face_size(3840) == 1600
    assert [face.size for face in cube_faces(800)] == [800] * 6
    with pytest.raises(ValueError, match="multiple of 32"):
        cube_faces(810)


def test_the_six_faces_are_proper_rotations_that_look_along_each_cube_axis_once() -> None:
    from dataforge.dual_fisheye_cube import cube_faces

    faces = cube_faces(FACE)
    assert [face.name for face in faces] == ["cube6_front0", "cube6_front1", "cube6_left", "cube6_right", "cube6_up", "cube6_down"]
    looks: list[tuple[float, ...]] = []
    for face in faces:
        rotation: Float64[ndarray, "3 3"] = face.cube_from_face
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0)
        looks.append(tuple(rotation[:, 2]))
        np.testing.assert_allclose(face.intrinsics, [[FACE / 2, 0, (FACE - 1) / 2], [0, FACE / 2, (FACE - 1) / 2], [0, 0, 1]])
    assert looks == [(0, 0, 1), (0, 0, -1), (-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0)]
    # Every direction is seen by exactly one face: the largest |coordinate| of a ray picks its face.
    rng = np.random.default_rng(0)
    for ray in rng.normal(size=(200, 3)):
        seen: list[bool] = []
        for face in faces:
            local: Float64[ndarray, "3"] = face.cube_from_face.T @ ray
            seen.append(bool(local[2] > 0 and abs(local[0]) < local[2] and abs(local[1]) < local[2]))
        assert sum(seen) == 1


def test_the_seam_is_the_centre_line_of_the_four_side_faces() -> None:
    from dataforge.dual_fisheye_cube import cube_faces, face_table

    for face in cube_faces(FACE):
        use0 = face_table(face, [camera(), camera()], LENS1_FROM_LENS0, (LENS, LENS)).use_lens0
        half: int = FACE // 2
        expected: dict[str, bool] = {"cube6_front0": True, "cube6_front1": False}
        if face.name in expected:
            assert (use0 == expected[face.name]).all()
            continue
        # Lens 0 holds the half toward +Z0: image right on left, image left on right, image bottom on up, top on down.
        sides = {
            "cube6_left": (slice(None), slice(half, None)),
            "cube6_right": (slice(None), slice(None, half)),
            "cube6_up": (slice(half, None), slice(None)),
            "cube6_down": (slice(None, half), slice(None)),
        }
        lens0 = np.zeros_like(use0)
        lens0[sides[face.name]] = True
        np.testing.assert_array_equal(use0, lens0)


def test_a_face_pixel_outside_the_lens_it_is_read_from_is_refused() -> None:
    from dataforge.dual_fisheye_cube import cube_faces, face_table

    centre: float = (LENS - 1) / 2.0
    narrow = insta360_io.MeiCamera("mei_v6", FOCAL, FOCAL, centre, centre, [XI, np.deg2rad(80.0)] + [0.0] * 13)
    with pytest.raises(ValueError, match="outside the lens"):
        face_table(cube_faces(FACE)[2], [narrow, narrow], LENS1_FROM_LENS0, (LENS, LENS))


def lens_pair() -> tuple[UInt8[ndarray, "h w 3"], UInt8[ndarray, "h w 3"]]:
    """Each lens painted from one colour-of-direction function (cube frame)."""
    u, v = np.meshgrid(np.arange(LENS, dtype=np.float64), np.arange(LENS, dtype=np.float64))
    lens_rays: Float64[ndarray, "h w 3"] = unproject(u, v)
    lens0: UInt8[ndarray, "h w 3"] = np.clip(np.round(colour(lens_rays)), 0, 255).astype(np.uint8)
    lens1: UInt8[ndarray, "h w 3"] = np.clip(np.round(colour(lens_rays @ LENS1_FROM_LENS0)), 0, 255).astype(np.uint8)
    return lens0, lens1


def join_faces(device: str, lens0: UInt8[ndarray, "h w 3"], lens1: UInt8[ndarray, "h w 3"]) -> UInt8[ndarray, "f n n 3"]:
    """``CubeJoin.faces`` of one lens pair on ``device``, back as ``f n n 3``."""
    import torch

    from dataforge.dual_fisheye_cube import CubeJoin, cube_faces, face_table

    tables = [face_table(face, [camera(), camera()], LENS1_FROM_LENS0, (LENS, LENS)) for face in cube_faces(FACE)]
    join = CubeJoin(tables, (LENS, LENS), torch.device(device))
    pair = [torch.from_numpy(image).permute(2, 0, 1)[None].to(device) for image in (lens0, lens1)]
    return join.faces(pair[0], pair[1])[:, 0].permute(0, 2, 3, 1).cpu().numpy()


def test_a_scene_at_infinity_joins_into_the_colour_of_each_face_s_own_rays() -> None:
    """Every joined face shows the colour of its own rays."""
    from dataforge.dual_fisheye_cube import cube_faces

    for face, joined in zip(cube_faces(FACE), join_faces("cpu", *lens_pair()), strict=True):
        expected: Float64[ndarray, "h w 3"] = colour(face.rays() @ face.cube_from_face.T)
        error: Float64[ndarray, "h w 3"] = np.abs(joined.astype(np.float64) - expected)
        # Bilinear interpolation of a smooth field plus the 0.5 rounding of the painted lenses; no seam step.
        assert error.max() < 2.0, f"{face.name}: {error.max():.2f}"


def test_one_remap_of_the_stacked_pair_is_cv2_s_remap_of_the_lens_each_pixel_reads() -> None:
    """Noise lenses, so every interpolation weight shows: within 1 of ``cv2.remap`` (fixed-point weights) everywhere."""
    import cv2

    from dataforge.dual_fisheye_cube import cube_faces, face_table

    rng = np.random.default_rng(0)
    lenses = rng.integers(0, 256, size=(2, LENS, LENS, 3), dtype=np.uint8)
    for face, joined in zip(cube_faces(FACE), join_faces("cpu", lenses[0], lenses[1]), strict=True):
        table = face_table(face, [camera(), camera()], LENS1_FROM_LENS0, (LENS, LENS))
        remapped = [cv2.remap(lens, table.map_x, table.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for lens in lenses]
        expected: UInt8[ndarray, "n n 3"] = np.where(table.use_lens0[..., None], remapped[0], remapped[1])
        assert np.abs(joined.astype(np.int16) - expected).max() <= 1, face.name


@pytest.mark.parametrize("mask_size", [LENS, LENS // 4])
def test_a_mask_face_is_cv2_s_nearest_remap_of_the_lens_mask_upsampled_by_contract_v2(mask_size: int) -> None:
    """Random labels at lens size and at a quarter of it: identical to ``cv2.INTER_NEAREST`` of the contract-v2 upsample."""
    import cv2

    from dataforge.dual_fisheye_cube import MaskJoin, cube_faces, face_table

    rng = np.random.default_rng(1)
    masks = rng.integers(0, 4, size=(2, mask_size, mask_size), dtype=np.uint8)
    pick: Int64[ndarray, " h"] = (2 * np.arange(LENS) + 1) * mask_size // (2 * LENS)
    tables = [face_table(face, [camera(), camera()], LENS1_FROM_LENS0, (LENS, LENS)) for face in cube_faces(FACE)]
    joined: UInt8[ndarray, "f n n"] = MaskJoin(tables, (LENS, LENS)).faces(masks[0], masks[1])
    for table, face_mask in zip(tables, joined, strict=True):
        remapped = [cv2.remap(mask[np.ix_(pick, pick)], table.map_x, table.map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for mask in masks]
        np.testing.assert_array_equal(face_mask, np.where(table.use_lens0, remapped[0], remapped[1]))


@pytest.mark.integration
def test_the_cuda_mask_join_is_the_host_join() -> None:
    import torch

    from dataforge.dual_fisheye_cube import MaskJoin, cube_faces, face_table

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    masks = np.random.default_rng(2).integers(0, 4, size=(2, LENS // 4, LENS // 4), dtype=np.uint8)
    tables = [face_table(face, [camera(), camera()], LENS1_FROM_LENS0, (LENS, LENS)) for face in cube_faces(FACE)]
    host: UInt8[ndarray, "f n n"] = MaskJoin(tables, (LENS, LENS)).faces(masks[0], masks[1])
    np.testing.assert_array_equal(MaskJoin(tables, (LENS, LENS), torch.device("cuda")).faces(masks[0], masks[1]), host)


@pytest.mark.integration
def test_the_cuda_join_of_noise_is_cv2_s_remap_within_one_level() -> None:
    """Noise, so every interpolation weight shows: ``grid_sample`` against ``cv2.remap`` of the lens each pixel reads."""
    import cv2
    import torch

    from dataforge.dual_fisheye_cube import cube_faces, face_table

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    rng = np.random.default_rng(2)
    lenses = rng.integers(0, 256, size=(2, LENS, LENS, 3), dtype=np.uint8)
    for face, joined in zip(cube_faces(FACE), join_faces("cuda", lenses[0], lenses[1]), strict=True):
        table = face_table(face, [camera(), camera()], LENS1_FROM_LENS0, (LENS, LENS))
        remapped = [cv2.remap(lens, table.map_x, table.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) for lens in lenses]
        expected: UInt8[ndarray, "n n 3"] = np.where(table.use_lens0[..., None], remapped[0], remapped[1])
        assert np.abs(joined.astype(np.int16) - expected).max() <= 1, face.name


def test_every_face_sits_at_the_midpoint_of_the_two_lens_centres() -> None:
    from dataforge.dual_fisheye_cube import cube_faces, face_from_rig

    lens_from_rig: list[Float64[ndarray, "4 4"]] = [np.eye(4), np.eye(4)]
    lens_from_rig[0][:3, :3] = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    lens_from_rig[1][:3, :3] = LENS1_FROM_LENS0 @ lens_from_rig[0][:3, :3]
    centres: list[Float64[ndarray, "3"]] = [np.array([0.01, -0.0166, 0.002]), np.array([0.01, 0.0166, 0.0])]
    for pose, centre in zip(lens_from_rig, centres, strict=True):
        pose[:3, 3] = -pose[:3, :3] @ centre
    for face in cube_faces(FACE):
        pose = face_from_rig(face, lens_from_rig)
        np.testing.assert_allclose(-pose[:3, :3].T @ pose[:3, 3], (centres[0] + centres[1]) / 2, atol=1e-12)
        np.testing.assert_allclose(pose[:3, :3].T, lens_from_rig[0][:3, :3].T @ face.cube_from_face, atol=1e-12)



def test_a_face_pixel_projected_past_the_lens_image_edge_is_an_error() -> None:
    """The Mei model accepts the ray, but an off-centre sensor ends before it lands: no silent black (or keep) pixels."""
    from dataforge.dual_fisheye_cube import cube_faces, face_table

    shifted = insta360_io.MeiCamera("mei_v6", FOCAL, FOCAL, (LENS - 1) / 2.0 + 120.0, (LENS - 1) / 2.0, [XI, HALF_FIELD] + [0.0] * 13)
    with pytest.raises(ValueError, match="outside the lens"):
        face_table(cube_faces(FACE)[0], [shifted, shifted], LENS1_FROM_LENS0, (LENS, LENS))

def run_with_timeout(target: Callable[[], object], seconds: float) -> object:
    """``target()``'s result or exception; a test failure, not a hung run, when it is still going after ``seconds``."""
    outcome: list[object] = []
    worker = threading.Thread(target=lambda: outcome.append(_call(target)), daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), f"still running after {seconds} s: the face encoders deadlocked"
    return outcome[0]


def _call(target: Callable[[], object]) -> object:
    try:
        return target()
    except ValueError as error:
        return error


SLOTS_HELD = threading.local()
"""Encoder slots the current thread holds through ``dual_fisheye_layers.nvenc_slot``."""


class FakeEncoder:
    """torchcodec's ``Encoder`` surface that ``encode_videos`` uses, without NVENC; it opens only while all six slots are held."""

    def add_video(self, **_: object) -> FakeEncoder:
        return self

    def add_frames(self, frames: object) -> None:
        del frames

    def open_file(self, dest: Path) -> FakeEncoder:
        assert getattr(SLOTS_HELD, "count", 0) == 6, "an encoder opened before all six slots were reserved"
        dest.write_bytes(b"")
        return self

    def __enter__(self) -> FakeEncoder:
        return self

    def __exit__(self, *exc: object) -> None:
        assert getattr(SLOTS_HELD, "count", 0) == 6, "the slots were released before an encoder closed"


@pytest.fixture
def slot_encoder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``encode_videos`` with its slot protocol (``nvenc_slot`` in ``tmp_path``, tracked per thread) and a fake torchcodec encoder."""
    import contextlib

    from simplecv import nvenc

    from dataforge import dual_fisheye_layers, video_encoding

    @contextlib.contextmanager
    def tracked_slot(count: int = 1) -> Iterator[tuple[int, ...]]:
        with video_encoding.nvenc_slot(count) as fds:
            SLOTS_HELD.count = count
            try:
                yield fds
            finally:
                SLOTS_HELD.count = 0

    monkeypatch.setattr(nvenc, "NVENC_SLOT_DIR", tmp_path / "slots")
    monkeypatch.setattr(dual_fisheye_layers, "nvenc_slot", tracked_slot)
    monkeypatch.setattr("torchcodec.encoders.Encoder", FakeEncoder)


def face_batches() -> Iterator[Tensor]:
    """20 batches of one 8 x 8 frame for each of six faces."""
    import torch

    return (torch.zeros((6, 1, 3, 8, 8), dtype=torch.uint8) for _ in range(20))


@pytest.mark.usefixtures("slot_encoder")
def test_six_faces_on_two_encoder_slots_fail_fast_instead_of_hanging(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch

    from dataforge.dual_fisheye_layers import encode_videos

    monkeypatch.setenv("DATAFORGE_NVENC_SLOTS", "2")
    videos: list[Path] = [tmp_path / f"{k}.mp4" for k in range(6)]
    outcome = run_with_timeout(lambda: encode_videos(face_batches(), videos, width=8, height=8, gop=10, cq=14, device=torch.device("cpu"), codec="av1_nvenc"), 20.0)
    assert isinstance(outcome, ValueError) and "capacity is 2" in str(outcome)
    assert not any(video.exists() for video in videos), "an encoder opened although the slots were refused"


@pytest.mark.usefixtures("slot_encoder")
def test_two_concurrent_cube_encodes_share_six_slots_without_deadlock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import torch

    from dataforge.dual_fisheye_layers import encode_videos

    monkeypatch.setenv("DATAFORGE_NVENC_SLOTS", "6")

    def one_run(name: str) -> int:
        return encode_videos(face_batches(), [tmp_path / f"{name}-{k}.mp4" for k in range(6)], width=8, height=8, gop=10, cq=14, device=torch.device("cpu"), codec="av1_nvenc")

    results: list[object] = []
    runs = [threading.Thread(target=lambda name=name: results.append(one_run(name)), daemon=True) for name in ("a", "b")]
    for run in runs:
        run.start()
    for run in runs:
        run.join(30.0)
    assert not any(run.is_alive() for run in runs), "two concurrent cube encodes deadlocked on the encoder slots"
    assert results == [20, 20]


def test_faces_encode_in_software_av1_with_the_nvenc_contract(tmp_path: Path) -> None:
    """A host without NVENC: SVT-AV1 writes yuv420p AV1, a keyframe every ``gop``, every frame in order."""
    import torch

    from dataforge.dual_fisheye_layers import encode_videos

    size: int = 96
    ramp = torch.arange(size, dtype=torch.uint8).expand(size, size)
    frames = torch.stack([torch.stack([ramp + 2 * k] * 3) for k in range(25)])
    batches = (frames[i : i + 5].unsqueeze(0).repeat(2, 1, 1, 1, 1) for i in range(0, 25, 5))
    videos: list[Path] = [tmp_path / f"{k}.mp4" for k in range(2)]
    assert encode_videos(batches, videos, width=size, height=size, gop=10, cq=14, device=torch.device("cpu"), codec="libsvtav1") == 25
    for video in videos:
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.codec.name in {"av1", "libdav1d", "libaom-av1"} and stream.codec_context.pix_fmt == "yuv420p"
            assert [k for k, packet in enumerate(p for p in container.demux(stream) if p.size) if packet.is_keyframe] == [0, 10, 20]
        with av.open(str(video)) as container:
            means = [float(frame.to_ndarray(format="gray").mean()) for frame in container.decode(video=0)]
        np.testing.assert_allclose(means, [float(ramp.float().mean()) + 2 * k for k in range(25)], atol=2.0)


@pytest.mark.parametrize(("nvenc_encodes_av1", "codec"), [(True, "av1_nvenc"), (False, "libsvtav1")])
def test_the_face_encoder_is_nvenc_only_where_nvenc_encodes_av1(monkeypatch: pytest.MonkeyPatch, nvenc_encodes_av1: bool, codec: str) -> None:
    """A CUDA GPU is not enough (the RTX 3060's NVENC has no AV1): the encoder follows the host probe alone."""
    from dataforge import dual_fisheye_layers

    monkeypatch.setattr(dual_fisheye_layers, "av1_nvenc_encodes", lambda: nvenc_encodes_av1)
    assert dual_fisheye_layers.av1_codec() == codec


def test_kb4_lens_projector_joins_cubemap_faces_and_rejects_folded_rays() -> None:
    """A dual-KB4 200-deg fisheye pair joins into all six faces with no seam step and rejects rays past its fold."""
    import torch

    from dataforge.dual_fisheye_cube import CubeJoin, Kb4Camera, cube_faces, face_table

    # Pure equidistant (k1..k4 = 0) so inverse unprojection is closed form: theta = r / f.
    f: float = 115.0
    centre: float = (LENS - 1) / 2.0
    kb4 = Kb4Camera(fx=f, fy=f, cx=centre, cy=centre, k=(0.0, 0.0, 0.0, 0.0))

    u, v = np.meshgrid(np.arange(LENS, dtype=np.float64), np.arange(LENS, dtype=np.float64))
    dx, dy = (u - centre) / f, (v - centre) / f
    theta: Float64[ndarray, "h w"] = np.hypot(dx, dy)
    sin_over_theta: Float64[ndarray, "h w"] = np.where(theta > 1e-12, np.sin(theta) / np.where(theta > 1e-12, theta, 1.0), 1.0)
    rays_local: Float64[ndarray, "h w 3"] = np.stack([dx * sin_over_theta, dy * sin_over_theta, np.cos(theta)], axis=-1)
    lens0: UInt8[ndarray, "h w 3"] = np.clip(np.round(colour(rays_local)), 0, 255).astype(np.uint8)
    lens1: UInt8[ndarray, "h w 3"] = np.clip(np.round(colour(rays_local @ LENS1_FROM_LENS0)), 0, 255).astype(np.uint8)

    faces = cube_faces(FACE)
    tables = [face_table(face, [kb4, kb4], LENS1_FROM_LENS0, (LENS, LENS)) for face in faces]
    join = CubeJoin(tables, (LENS, LENS), torch.device("cpu"))
    pair = [torch.from_numpy(image).permute(2, 0, 1)[None] for image in (lens0, lens1)]
    joined: UInt8[ndarray, "f n n 3"] = join.faces(pair[0], pair[1])[:, 0].permute(0, 2, 3, 1).numpy()
    for face, face_img in zip(faces, joined, strict=True):
        expected: Float64[ndarray, "n n 3"] = colour(face.rays() @ face.cube_from_face.T)
        assert np.abs(face_img.astype(np.float64) - expected).max() < 2.0, face.name

    # A strongly negative k1 folds well before 90 deg; rays past the fold must be invalid.
    folded = Kb4Camera(fx=f, fy=f, cx=centre, cy=centre, k=(-0.5, 0.0, 0.0, 0.0))
    _, valid = folded.project(np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64))
    assert valid.tolist() == [True, False, False]


@pytest.mark.parametrize("scale", [1.0, 1e3])
def test_a_kb4_lens_that_never_folds_holds_the_front_pole_but_not_the_rear_one(scale: float) -> None:
    """A lens monotonic up to 180 deg: the optical axis is the principal point; straight behind the lens has no direction
    in the image, so no pixel, while a ray just off it lands on the rim at ``r = f theta``."""
    from dataforge.dual_fisheye_cube import Kb4Camera

    lens = Kb4Camera(fx=100.0, fy=100.0, cx=50.0, cy=40.0, k=(0.0, 0.0, 0.0, 0.0))
    near_rear: Float64[ndarray, "3"] = np.array([np.sin(3.0), 0.0, np.cos(3.0)])
    pixels, valid = lens.project(scale * np.stack([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], near_rear]))
    assert valid.tolist() == [True, False, True]
    np.testing.assert_allclose(pixels[[0, 2]], [[50.0, 40.0], [350.0, 40.0]], atol=1e-9)


@pytest.mark.parametrize("scale", [1e-20, 1e-11, 1.0, 1e20])
def test_a_kb4_lens_reads_a_rays_direction_and_not_its_length(scale: float) -> None:
    from dataforge.dual_fisheye_cube import Kb4Camera

    lens = Kb4Camera(fx=100.0, fy=100.0, cx=50.0, cy=40.0, k=(0.0, 0.0, 0.0, 0.0))
    # On the axis, within rounding of it, atan(0.05) off it, 90 deg off it; then behind the lens, within rounding of the axis.
    rays: Float64[ndarray, "n 3"] = np.array([[0.0, 0.0, 1.0], [1e-13, 0.0, 1.0], [0.05, 0.0, 1.0], [0.0, 1.0, 0.0], [1e-13, 0.0, -1.0]])
    pixels, valid = lens.project(scale * rays)
    assert valid.tolist() == [True, True, True, True, False]
    np.testing.assert_allclose(pixels[:4], [[50.0, 40.0], [50.0, 40.0], [54.995839572194, 40.0], [50.0, 197.079632679490]], atol=1e-9)


def test_a_kb4_lens_holds_no_ray_that_is_not_finite() -> None:
    from dataforge.dual_fisheye_cube import Kb4Camera

    lens = Kb4Camera(fx=100.0, fy=100.0, cx=50.0, cy=40.0, k=(0.0, 0.0, 0.0, 0.0))
    rays: Float64[ndarray, "n 3"] = np.array([[np.nan, 0.0, 1.0], [0.0, 0.0, np.nan], [np.inf, 0.0, 1.0], [0.0, 0.0, np.inf], [0.0, 0.0, -np.inf], [0.1, 0.0, 1.0]])
    _, valid = lens.project(rays)
    assert valid.tolist() == [False] * 5 + [True]


def write_kb4_base(base: Path) -> None:
    """A base recording with the statics of two back-to-back 1472x1440 KB4 lenses, and no video."""
    from simplecv.camera_parameters import Extrinsics, Fisheye62Parameters, Intrinsics, KannalaBrandtDistortion

    from dataforge import writing
    from dataforge.logging_toolkit import log_camera_node

    cam_t_rig = [np.eye(4, dtype=np.float64), np.diag([-1.0, 1.0, -1.0, 1.0])]
    with writing.atomic_recording(base, recording_id="kb4__seg") as rec:
        for idx, pose in enumerate(cam_t_rig):
            params = Fisheye62Parameters(
                name=f"cam{idx}",
                intrinsics=Intrinsics.from_focal_principal_point(camera_conventions="RDF", fl_x=465.0, fl_y=465.5, cx=730.0, cy=720.0, width=1472, height=1440),
                extrinsics=Extrinsics(cam_R_world=pose[:3, :3], cam_t_world=pose[:3, 3]),
                distortion=KannalaBrandtDistortion(k1=0.025, k2=-0.01, k3=-0.001, k4=0.0001),
            )
            log_camera_node(rec, 0, idx, params, name=f"cam{idx}", kind="rgb", image_plane_distance=0.05, camera_model="kb4")


def test_cameras_from_recording_reads_kb4_lenses(tmp_path: Path) -> None:
    """``dual_fisheye_layers.cameras_from_recording`` decodes KB4 dual-fisheye bases into ``Kb4Camera`` projectors."""
    from dataforge.dual_fisheye_cube import Kb4Camera
    from dataforge.dual_fisheye_layers import cameras_from_recording

    base: Path = tmp_path / "kb4_base.rrd"
    write_kb4_base(base)
    lenses = cameras_from_recording(base)
    assert lenses.size == (1472, 1440)
    assert all(isinstance(cam, Kb4Camera) for cam in lenses.cameras)
    cam0 = lenses.cameras[0]
    assert isinstance(cam0, Kb4Camera)
    assert cam0.fx == pytest.approx(465.0)
    assert cam0.k == pytest.approx((0.025, -0.01, -0.001, 0.0001))
    np.testing.assert_allclose(lenses.lens1_from_lens0, np.diag([-1.0, 1.0, -1.0]), atol=1e-6)


def test_a_face_size_of_zero_is_refused_not_replaced_by_the_default(tmp_path: Path) -> None:
    from dataforge.dual_fisheye_layers import face_rig

    base: Path = tmp_path / "kb4_base.rrd"
    write_kb4_base(base)
    with pytest.raises(ValueError, match="face size 0 is not a positive multiple"):
        face_rig(base, 0)


def test_a_kb4_lens_with_terms_the_projector_lacks_is_refused(tmp_path: Path) -> None:
    """simplecv writes ``[k1 .. k6, p1, p2]``; ``Kb4Camera`` projects k1 .. k4 only, so a non-zero further term is an error."""
    import rerun as rr
    from simplecv.rerun_custom_types import CameraDistortion, PinholeWithDistortion

    from dataforge import writing
    from dataforge.dual_fisheye_layers import cameras_from_recording

    base: Path = tmp_path / "base.rrd"
    k: list[list[float]] = [[465.0, 0.0, 730.0], [0.0, 465.0, 720.0], [0.0, 0.0, 1.0]]
    distortion = CameraDistortion("kannala_brandt", np.array([0.025, -0.01, -0.001, 0.0001, 0.002, 0.0, 0.0, 0.0], dtype=np.float32))
    with writing.atomic_recording(base, recording_id="kb__seg") as rec:
        for cam in range(2):
            node: str = f"/world/rig_00/cam_0{cam}"
            rec.log(node, rr.Transform3D(mat3x3=np.eye(3), translation=[0.0, 0.0, 0.0], relation=rr.TransformRelation.ChildFromParent), static=True)
            rec.log(f"{node}/pinhole", PinholeWithDistortion(rr.Pinhole(image_from_camera=k, width=1472, height=1440), distortion), static=True)
    with pytest.raises(ValueError, match="beyond k4"):
        cameras_from_recording(base)


def test_each_dual_fisheye_dataset_has_its_own_cube_rate() -> None:
    """Insta360's faces feed SfM, masks and splats that read every one of them, so they stay at 3 Hz (every tenth frameset,
    a keyframe every ten faces); Hilti's keep the camera's 30 Hz with a keyframe a second."""
    from dataforge.datasets.hilti2026 import Hilti2026Config
    from dataforge.datasets.insta360 import Insta360Config

    insta: Insta360Config = Insta360Config()
    hilti: Hilti2026Config = Hilti2026Config()
    assert (insta.cube_stride, insta.cube_gop) == (10, 10)
    assert (hilti.cube_stride, hilti.cube_gop) == (1, 30)


def test_rotated_kb4_dual_fisheye_far_points_agree_across_all_straddling_seams() -> None:
    """Synthetic far points projected through both 180-deg-rotated KB4 lenses land at the same cube face pixel (< 1e-6 px)."""
    from scipy.spatial.transform import Rotation

    from dataforge.basalt import CalibratedCamera, Kb4Intrinsics, camera_parameters, rig_pose, rotate_camera_cw
    from dataforge.dual_fisheye_cube import Kb4Camera, cube_faces, face_from_rig, face_table, project_pair

    resolution: tuple[int, int] = (1472, 1440)
    width, height = resolution
    # Non-ideal back-to-back extrinsics (~1 deg roll, ~0.5 deg yaw/pitch) and asymmetric off-centre KB4 intrinsics.
    cam0_T_imu: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    cam0_T_imu[:3, :3] = Rotation.from_euler("xyz", [0.4, -0.3, 0.8], degrees=True).as_matrix()
    cam0_T_imu[:3, 3] = np.array([0.02, 0.015, -0.015], dtype=np.float64)
    cam1_T_imu: Float64[ndarray, "4 4"] = np.eye(4, dtype=np.float64)
    cam1_T_imu[:3, :3] = Rotation.from_euler("xyz", [-0.2, 0.5, -1.1], degrees=True).as_matrix() @ np.diag([-1.0, 1.0, -1.0]) @ cam0_T_imu[:3, :3]
    cam1_T_imu[:3, 3] = np.array([-0.02, 0.015, -0.024], dtype=np.float64)

    raw_models: tuple[Kb4Intrinsics, Kb4Intrinsics] = (
        Kb4Intrinsics(fx=465.30, fy=465.32, cx=730.05, cy=720.14, k1=0.0258, k2=-0.0109, k3=-0.0017, k4=0.00015),
        Kb4Intrinsics(fx=465.44, fy=465.47, cx=733.44, cy=718.74, k1=0.0247, k2=-0.0108, k3=-0.0016, k4=0.00014),
    )
    raw_kb4: list[Kb4Camera] = [
        Kb4Camera(fx=m.fx, fy=m.fy, cx=m.cx, cy=m.cy, k=(m.k1, m.k2, m.k3, m.k4)) for m in raw_models
    ]

    rot_kb4: list[Kb4Camera] = []
    lens_from_rig: list[Float64[ndarray, "4 4"]] = []
    for idx, (cam_T_imu, model) in enumerate(zip((cam0_T_imu, cam1_T_imu), raw_models, strict=True)):
        raw_cam = CalibratedCamera(index=idx, rig_pose=rig_pose(np.linalg.inv(cam_T_imu)), resolution=resolution, model=model)
        rot_cam = rotate_camera_cw(raw_cam, 2)
        params = camera_parameters(rot_cam, name=f"cam{idx}")
        assert isinstance(rot_cam.model, Kb4Intrinsics)
        rot_kb4.append(
            Kb4Camera(
                fx=rot_cam.model.fx,
                fy=rot_cam.model.fy,
                cx=rot_cam.model.cx,
                cy=rot_cam.model.cy,
                k=(rot_cam.model.k1, rot_cam.model.k2, rot_cam.model.k3, rot_cam.model.k4),
            )
        )
        lens_from_rig.append(np.asarray(params.extrinsics.cam_T_world, dtype=np.float64))

    lens1_from_lens0: Float64[ndarray, "3 3"] = lens_from_rig[1][:3, :3] @ lens_from_rig[0][:3, :3].T
    faces = cube_faces(608)
    for face in faces[2:]:
        # Verify the table builds cleanly and check far directions right along and straddling the seam.
        table = face_table(face, rot_kb4, lens1_from_lens0, resolution)
        assert table.map_x.shape == (608, 608)

        face_T_rig: Float64[ndarray, "4 4"] = face_from_rig(face, lens_from_rig)
        k_face: Float64[ndarray, "3 3"] = face.intrinsics
        # Sample 21 directions along the face's centre seam (z0 == 0) plus offsets ±1 px across the seam.
        span: Float64[ndarray, "21"] = np.linspace(-0.75, 0.75, 21, dtype=np.float64)
        is_vertical_seam: bool = face.name in {"cube6_left", "cube6_right"}
        face_dirs: list[Float64[ndarray, "3"]] = []
        for offset in (-1.0 / k_face[0, 0], 0.0, 1.0 / k_face[0, 0]):
            for coord in span:
                face_dirs.append(np.array([offset, coord, 1.0] if is_vertical_seam else [coord, offset, 1.0], dtype=np.float64))
        dirs_face: Float64[ndarray, "n 3"] = np.stack(face_dirs)
        dirs_rig: Float64[ndarray, "n 3"] = dirs_face @ face_T_rig[:3, :3]
        dirs_lens0: Float64[ndarray, "n 3"] = dirs_rig @ lens_from_rig[0][:3, :3].T

        # 1. Both rotated lenses' project_pair coordinates must match raw-lens projection + 180-deg pixel flip to < 1e-6 px.
        pair_uv, held = project_pair(rot_kb4, lens1_from_lens0, resolution, dirs_lens0)
        assert held.all(), f"{face.name}: seam directions must lie inside both lenses' 200-deg FOV"
        for idx, (cam_T_imu, kb_raw) in enumerate(zip((cam0_T_imu, cam1_T_imu), raw_kb4, strict=True)):
            uv_raw, valid_raw = kb_raw.project(np.ascontiguousarray(dirs_rig @ cam_T_imu[:3, :3].T))
            assert valid_raw.all()
            uv_flipped: Float64[ndarray, "n 2"] = np.stack([(width - 1) - uv_raw[:, 0], (height - 1) - uv_raw[:, 1]], axis=-1)
            err_lens: float = float(np.linalg.norm(pair_uv[idx] - uv_flipped, axis=-1).max())
            assert err_lens < 1e-6, f"{face.name} cam{idx}: rotated projection disagreed with 180-deg pixel flip by {err_lens:.3e} px"

        # 2. Unprojecting each lens's pixel back into cube/face coordinates must land on the exact same face pixel (< 1e-6 px).
        expected_face_uv: Float64[ndarray, "n 2"] = (dirs_face @ k_face.T)[:, :2]
        for idx, (cam, pose) in enumerate(zip(rot_kb4, lens_from_rig, strict=True)):
            dx: Float64[ndarray, " n"] = (pair_uv[idx, :, 0] - cam.cx) / cam.fx
            dy: Float64[ndarray, " n"] = (pair_uv[idx, :, 1] - cam.cy) / cam.fy
            theta_d: Float64[ndarray, " n"] = np.hypot(dx, dy)
            theta: Float64[ndarray, " n"] = theta_d.copy()
            k1, k2, k3, k4 = cam.k
            for _ in range(12):
                t2: Float64[ndarray, " n"] = theta * theta
                poly: Float64[ndarray, " n"] = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4)))) - theta_d
                dpoly: Float64[ndarray, " n"] = 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))
                theta -= poly / dpoly
            scale: Float64[ndarray, " n"] = np.where(theta_d > 1e-12, np.sin(theta) / np.where(theta_d > 1e-12, theta_d, 1.0), 1.0)
            rays_cam: Float64[ndarray, "n 3"] = np.stack([dx * scale, dy * scale, np.cos(theta)], axis=-1)
            rays_face: Float64[ndarray, "n 3"] = (rays_cam @ pose[:3, :3]) @ face_T_rig[:3, :3].T
            recovered_face_uv: Float64[ndarray, "n 2"] = (rays_face / rays_face[:, 2:3] @ k_face.T)[:, :2]
            face_err: float = float(np.linalg.norm(recovered_face_uv - expected_face_uv, axis=-1).max())
            assert face_err < 1e-6, f"{face.name} cam{idx}: face pixel round-trip error {face_err:.3e} px"
