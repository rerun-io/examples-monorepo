"""Contract tests for the DMap multi-view backend: LoopMap's result with cameras refined by dense matching and bundle adjustment."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from conftest import integration, requires_cuda

pytest.importorskip("dmap", reason="DMap is installed only in the monoprior environments")
pytest.importorskip("loopmap", reason="LoopMap is installed only in the monoprior environments")

from monopriors.models.multiview.dmap_refinement import RefinedCameras, SceneGeometry, checkpoint_files, combine, dmap_settings  # noqa: E402
from monopriors.models.multiview.multiview_predictor import (  # noqa: E402
    CheckpointUnavailableError,
    DMapBackend,
    DMapConfig,
    DMapFocal,
    MultiviewPredictor,
    MultiviewPredictorConfig,
    UnsupportedPhotosError,
)


def _poses(x: list[float]) -> np.ndarray:
    poses = np.tile(np.eye(4), (len(x), 1, 1))
    poses[:, 0, 3] = x
    return poses


def _intrinsics(focal_px: list[float]) -> np.ndarray:
    return np.array([[[f, 0.0, 16.0], [0.0, f, 12.0], [0.0, 0.0, 1.0]] for f in focal_px])


def _start(x: list[float]) -> SceneGeometry:
    """Cameras in a line that look down +Z at a plane 2 units away, all with a focal length of 25 px on a 32 x 24 grid."""
    return SceneGeometry(
        world_T_cam=_poses(x),
        intrinsics=_intrinsics([25.0] * len(x)),
        depth=np.full((len(x), 24, 32), 2.0, np.float32),
        refined=np.zeros(len(x), dtype=bool),
    )


def test_refined_photos_get_dmaps_camera_and_loopmaps_depth_at_dmaps_scale() -> None:
    start = _start([0.0, 1.0])
    # DMap's world is 3 times larger; it solved a quarter of the pixels, and the rest of its grid is empty (0).
    depth = np.zeros((2, 6, 8), np.float32)
    depth[:, :3] = 6.0
    cameras = RefinedCameras(views=np.array([0, 1]), world_T_cam=_poses([0.0, 3.0]), intrinsics=_intrinsics([110.0, 110.0]), depth=depth)

    scene = combine(start, cameras)

    np.testing.assert_allclose(scene.world_T_cam[:, 0, 3], [0.0, 3.0])
    np.testing.assert_allclose(scene.intrinsics[:, 0, 0], [110.0, 110.0])
    assert scene.depth.shape == (2, 24, 32)
    np.testing.assert_allclose(scene.depth, 6.0, rtol=1e-6)


def test_a_photo_dmap_leaves_out_keeps_loopmaps_camera_in_the_refined_world() -> None:
    start = _start([0.0, 1.0, 2.0, 5.0])
    # Photos 0, 1 and 3 are refined in a world 2 times larger and shifted by 10; photo 2 has no link.
    cameras = RefinedCameras(
        views=np.array([0, 1, 3]), world_T_cam=_poses([10.0, 12.0, 20.0]), intrinsics=_intrinsics([110.0] * 3), depth=np.full((3, 6, 8), 4.0, np.float32)
    )

    scene = combine(start, cameras)

    np.testing.assert_allclose(scene.world_T_cam[:, 0, 3], [10.0, 12.0, 14.0, 20.0], atol=1e-6)
    np.testing.assert_allclose(scene.world_T_cam[2, :3, :3], np.eye(3), atol=1e-6)
    np.testing.assert_allclose(scene.intrinsics[:, 0, 0], [110.0, 110.0, 25.0, 110.0])
    np.testing.assert_allclose(scene.depth[2], 4.0, rtol=1e-6)
    assert scene.refined.tolist() == [True, True, False, True]


class FakeRefiner:
    """Two 128 x 96 photos, 3 units apart, 6 units from a plane, with a focal length of 110 px (27.5 on the depth grid)."""

    refined: ClassVar[list[bool]] = [True, True]

    def __init__(self, *, local_files_only: bool) -> None:
        assert local_files_only
        self.focals: list[DMapFocal] = []

    def __call__(self, rgb_list: list[np.ndarray], *, focal: DMapFocal) -> SceneGeometry:
        self.focals.append(focal)
        return SceneGeometry(
            world_T_cam=_poses([0.0, 3.0]),
            intrinsics=_intrinsics([27.5, 27.5]),
            depth=np.full((2, 24, 32), 6.0, np.float32),
            refined=np.array(self.refined),
        )

    def close(self) -> None:
        pass


@pytest.fixture
def predictor(monkeypatch: pytest.MonkeyPatch) -> MultiviewPredictor:
    monkeypatch.setattr("monopriors.models.multiview.dmap_refinement.DMapRefiner", FakeRefiner)
    return MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", device="cuda", local_files_only=True))


def test_the_backend_returns_one_prediction_per_photo_in_photo_pixels(predictor: MultiviewPredictor) -> None:
    photos = [np.zeros((96, 128, 3), np.uint8)] * 2

    predictions = predictor(photos)

    assert [prediction.depth_map.shape for prediction in predictions] == [(96, 128)] * 2
    for prediction in predictions:
        intrinsics = prediction.pinhole_param.intrinsics
        assert (intrinsics.fl_x, intrinsics.cx, intrinsics.cy) == pytest.approx((110.0, 64.0, 48.0))
        assert prediction.confidence_mask is None
        assert prediction.valid_mask is not None and prediction.valid_mask.all()
        np.testing.assert_allclose(prediction.depth_map, 6.0)
    centres = [prediction.pinhole_param.extrinsics.world_t_cam for prediction in predictions]
    assert np.linalg.norm(centres[0] - centres[1]) == pytest.approx(3.0, abs=1e-5)


def test_a_photo_without_links_is_named_on_every_call(
    predictor: MultiviewPredictor, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(FakeRefiner, "refined", [True, False])
    photos = [np.zeros((96, 128, 3), np.uint8)] * 2

    for _ in range(2):
        predictions = predictor(photos)
        assert [prediction.camera_refined for prediction in predictions] == [True, False]
        assert "could not link camera_1 (photo 2) to" in capsys.readouterr().out


def test_the_focal_length_choice_is_per_call_and_keeps_the_loaded_models(predictor: MultiviewPredictor) -> None:
    photos = [np.zeros((96, 128, 3), np.uint8)] * 2
    loaded = predictor.config

    for focal in ("shared", "per-photo"):
        predictor.config = replace(loaded, dmap=DMapConfig(focal=focal))
        assert predictor.config.cache_key == loaded.cache_key
        predictor(photos)

    backend = predictor.backend
    assert isinstance(backend, DMapBackend) and isinstance(backend.refiner, FakeRefiner)
    assert backend.refiner.focals == ["shared", "per-photo"]


@pytest.mark.parametrize(("focal", "cameras"), [("shared", 1), ("per-photo", 3)])
def test_dmap_solves_one_focal_length_per_camera_or_one_for_all(focal: DMapFocal, cameras: int, tmp_path: Path) -> None:
    from dmap.config import load
    from dmap.pipeline.reconstruct import photo_headers
    from dmap.pipeline.resolution import resolve_scene
    from PIL import Image

    (tmp_path / "photos").mkdir()
    for index in range(3):
        Image.new("RGB", (128, 96)).save(tmp_path / "photos" / f"{index}.bmp")

    scene = resolve_scene(load((), overrides=dmap_settings(focal)), photo_headers(tmp_path / "photos"), out=tmp_path)

    assert len(set(scene.photos.labels)) == cameras


def test_one_photo_has_nothing_to_match(predictor: MultiviewPredictor) -> None:
    with pytest.raises(UnsupportedPhotosError, match="at least two photos"):
        predictor([np.zeros((96, 128, 3), np.uint8)])


@pytest.mark.parametrize("other_hw", [(128, 96), (72, 128)])
def test_photos_of_different_shapes_are_refused(predictor: MultiviewPredictor, other_hw: tuple[int, int]) -> None:
    with pytest.raises(UnsupportedPhotosError, match="photos of one shape"):
        predictor([np.zeros((96, 128, 3), np.uint8), np.zeros((*other_hw, 3), np.uint8)])


def test_dmaps_no_overlap_error_starts_with_the_words_the_backend_looks_for() -> None:
    from dmap.pipeline.reconstruct import connected

    with pytest.raises(ValueError, match="^No overlap"):
        connected(["a", "b"], np.array([[0, 1]]), np.array([False]), print, "weak matches")


def test_dmap_needs_a_gpu() -> None:
    with pytest.raises(ValueError, match="CUDA"):
        MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", device="cpu"))


def test_missing_weights_name_the_way_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(repo_id: str, *_args: object, **_kwargs: object) -> str:
        raise LocalEntryNotFoundError(f"{repo_id} is not in the local cache")

    monkeypatch.setattr("monopriors.models.multiview.dmap_refinement.hf_hub_download", missing)

    with pytest.raises(CheckpointUnavailableError, match="facebook/loopmap is not in the local cache.*model-name vggt"):
        MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", device="cuda", local_files_only=True))


def test_a_missing_matching_refiner_is_named_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("monopriors.models.multiview.dmap_refinement.hf_hub_download", lambda *_args, **_kwargs: str(tmp_path / "checkpoint"))
    monkeypatch.setattr("torch.hub.get_dir", lambda: str(tmp_path))

    with pytest.raises(CheckpointUnavailableError, match="romaomega.pth is missing"):
        MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", device="cuda", local_files_only=True))


def _texture(seed: int) -> np.ndarray:
    import cv2

    noise = np.random.default_rng(seed).integers(0, 256, size=(60, 100, 3), dtype=np.uint8)
    return cv2.resize(noise, (800, 480), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def cuda_predictor() -> Iterator[MultiviewPredictor]:
    """The real backend with one shared focal length: on a flat scene seen face-on, one per photo trades off with the distance."""
    try:
        checkpoint_files(local_files_only=True)
    except FileNotFoundError as error:
        pytest.skip(f"a checkpoint of the dmap backend is not in the local caches: {error}")
    predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", local_files_only=True, dmap=DMapConfig(focal="shared")))
    yield predictor
    predictor.close()


@integration
@requires_cuda
def test_dmap_refines_overlapping_views_and_names_the_photo_without_links(
    cuda_predictor: MultiviewPredictor, capsys: pytest.CaptureFixture[str]
) -> None:
    """Three views shifted by 40 px over one texture, and a photo of something else between them."""
    texture = _texture(0)
    views = [np.ascontiguousarray(texture[:, x : x + 640]) for x in (0, 40, 80)]

    predictions = cuda_predictor([views[0], views[1], np.ascontiguousarray(_texture(1)[:, :640]), views[2]])

    assert [prediction.camera_refined for prediction in predictions] == [True, True, False, True]
    assert "could not link camera_2 (photo 3) to" in capsys.readouterr().out
    refined = [predictions[index] for index in (0, 1, 3)]
    for prediction in refined:
        intrinsics = prediction.pinhole_param.intrinsics
        assert (intrinsics.cx, intrinsics.cy) == pytest.approx((320.0, 240.0), abs=1.0)
        assert intrinsics.fl_x == pytest.approx(intrinsics.fl_y, rel=0.01)
        assert (prediction.depth_map > 0).all()
    steps = np.linalg.norm(np.diff([prediction.pinhole_param.extrinsics.world_t_cam for prediction in refined], axis=0), axis=1)
    assert steps[0] == pytest.approx(steps[1], rel=0.05)
    # 40 px at the photos' focal length and distance: only the solved cameras and the depth's scale together give this.
    distance = np.median(refined[1].depth_map)
    assert steps[0] == pytest.approx(40.0 * distance / refined[1].pinhole_param.intrinsics.fl_x, rel=0.05)


@integration
@requires_cuda
def test_photos_with_nothing_in_common_all_keep_loopmaps_cameras(cuda_predictor: MultiviewPredictor) -> None:
    predictions = cuda_predictor([np.ascontiguousarray(_texture(seed)[:, :640]) for seed in (0, 1)])

    assert [prediction.camera_refined for prediction in predictions] == [False, False]


@integration
@requires_cuda
def test_the_solver_measures_the_cublas_workspace_that_torch_2_12_does_not_report() -> None:
    """Recipe patch 0002; only sets above about 73 photos reach it."""
    import torch
    from dsolve.runtime.extern.internals import cublas_call_bytes, cublas_workspace_bytes

    torch.cuda.init()
    size = cublas_workspace_bytes()
    assert size > 0
    assert cublas_call_bytes(torch.device("cuda", 0)) in (0, size)
