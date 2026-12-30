"""Contract tests for the DMap multi-view backend: LoopMap's result with cameras refined by dense matching and bundle adjustment."""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar, Literal
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from conftest import integration, requires_cuda

pytest.importorskip("dmap", reason="DMap is installed only in the monoprior environments")
pytest.importorskip("loopmap", reason="LoopMap is installed only in the monoprior environments")

from dmap.config import Compute  # noqa: E402
from dmap.pipeline.presets import PipelinePreset  # noqa: E402
from dmap.pipeline.scene import FrontEnd  # noqa: E402

from monopriors.models.multiview import dmap_refinement  # noqa: E402
from monopriors.models.multiview.dmap_refinement import (  # noqa: E402
    CheckpointFiles,
    DMapRefiner,
    LoopMapWithStart,
    RefinedCameras,
    SceneGeometry,
    checkpoint_files,
    combine,
    dmap_config,
)
from monopriors.models.multiview.multiview_model import MultiviewModelPredictions  # noqa: E402
from monopriors.models.multiview.multiview_predictor import (  # noqa: E402
    BackendUnavailableError,
    CheckpointUnavailableError,
    DMapBackend,
    DMapConfig,
    DMapFocal,
    LoopMapBackend,
    MultiviewPredictor,
    MultiviewPredictorConfig,
    UnsupportedPhotosError,
    refinement_note,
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


def test_refined_photos_get_dmaps_camera_and_loopmaps_depth_at_each_photos_own_scale() -> None:
    start = _start([0.0, 1.0])
    # DMap's cameras are 3 times farther apart, but its depths are 4 and 5 times LoopMap's; half of its grid is empty (0).
    depth = np.zeros((2, 6, 8), np.float32)
    depth[0, :3] = 8.0
    depth[1, :3] = 10.0
    cameras = RefinedCameras(views=np.array([0, 1]), world_T_cam=_poses([0.0, 3.0]), intrinsics=_intrinsics([110.0, 110.0]), depth=depth)

    scene = combine(start, cameras)

    np.testing.assert_allclose(scene.world_T_cam[:, 0, 3], [0.0, 3.0])
    np.testing.assert_allclose(scene.intrinsics[:, 0, 0], [110.0, 110.0])
    assert scene.depth.shape == (2, 24, 32)
    np.testing.assert_allclose(scene.depth[0], 8.0, rtol=1e-6)
    np.testing.assert_allclose(scene.depth[1], 10.0, rtol=1e-6)
    assert scene.refined.all()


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


def test_photos_from_one_spot_keep_loopmaps_own_result() -> None:
    """No parallax ties the depth scale of one photo to the next, so DMap's scales are arbitrary."""
    start = _start([0.0, 0.002])
    depth = np.stack([np.full((6, 8), 0.1, np.float32), np.full((6, 8), 25.0, np.float32)])

    scene = combine(start, RefinedCameras(np.array([0, 1]), _poses([0.0, 0.002]), _intrinsics([110.0] * 2), depth))

    assert scene.loopmap_only is not None and "one spot" in scene.loopmap_only
    assert not scene.refined.any()
    np.testing.assert_array_equal(scene.depth, start.depth)


def test_unified_memory_mem_get_info_reports_host_available_only_on_integrated_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """On integrated CUDA SoCs (e.g. DGX Spark), report cgroup-capped host_available; leave discrete GPUs untouched."""
    gib: int = 2**30
    orig_called: list[object] = []

    def fake_mem_get_info(device: object = None) -> tuple[int, int]:
        orig_called.append(device)
        return (1 * gib, 128 * gib)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", fake_mem_get_info)
    monkeypatch.setattr("dsolve.compiler.host_memory.host_available", lambda: 40 * gib)

    # Discrete GPU: context manager is a no-op.
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(is_integrated=0))
    with dmap_refinement.unified_memory_mem_get_info():
        assert torch.cuda.mem_get_info() == (1 * gib, 128 * gib)

    # Integrated GPU: reports cgroup-capped host_available, supports nested/exception exit and device= kwarg.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: SimpleNamespace(is_integrated=1))
    with dmap_refinement.unified_memory_mem_get_info():
        assert torch.cuda.mem_get_info(device=0) == (40 * gib, 128 * gib)
        with pytest.raises(RuntimeError, match="boom"), dmap_refinement.unified_memory_mem_get_info():
            assert torch.cuda.mem_get_info() == (40 * gib, 128 * gib)
            raise RuntimeError("boom")
        # Outer context still holds the patch cleanly after inner context exited on exception.
        assert torch.cuda.mem_get_info() == (40 * gib, 128 * gib)

    # A cgroup limit below the machine's free memory counts too.
    monkeypatch.setattr("dsolve.compiler.host_memory.host_available", lambda: gib // 2)
    with dmap_refinement.unified_memory_mem_get_info():
        assert torch.cuda.mem_get_info() == (gib // 2, 128 * gib)
    assert torch.cuda.mem_get_info is fake_mem_get_info


class FakeRefiner:
    """Two 128 x 96 photos, 3 units apart, 6 units from a plane, with a focal length of 110 px (27.5 on the depth grid)."""

    refined: ClassVar[list[bool]] = [True, True]

    def __init__(self, *, local_files_only: bool) -> None:
        assert local_files_only
        self.focals: list[DMapFocal] = []
        self.error: Exception | None = None
        self.unloads: int = 0

    def __call__(self, rgb_list: list[np.ndarray], *, focal: DMapFocal) -> SceneGeometry:
        self.focals.append(focal)
        if self.error is not None:
            raise self.error
        return SceneGeometry(
            world_T_cam=_poses([0.0, 3.0]),
            intrinsics=_intrinsics([27.5, 27.5]),
            depth=np.full((2, 24, 32), 6.0, np.float32),
            refined=np.array(self.refined),
        )

    def unload(self) -> None:
        self.unloads += 1

    def close(self) -> None:
        pass


class FakeLoopMap(LoopMapBackend):
    """LoopMap alone: every photo at depth 1, one unit apart."""

    loads: ClassVar[int] = 0

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        type(self).loads += 1

    def _run_and_decode(self, images: torch.Tensor, config: MultiviewPredictorConfig) -> MultiviewModelPredictions:
        n, _, h, w = images.shape
        poses = np.linalg.inv(_poses([float(index) for index in range(n)])).astype(np.float32)
        return MultiviewModelPredictions(
            depth=np.ones((1, n, h, w, 1), np.float32),
            depth_conf=None,
            intrinsic=np.tile(np.array([[400.0, 0.0, w / 2], [0.0, 400.0, h / 2], [0.0, 0.0, 1.0]], np.float32), (1, n, 1, 1)),
            cam_T_world_b34=poses[None, :, :3],
        )


@pytest.fixture
def predictor(monkeypatch: pytest.MonkeyPatch) -> MultiviewPredictor:
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.Tensor.to", lambda tensor, *_args, **_kwargs: tensor)
    monkeypatch.setattr("monopriors.models.multiview.multiview_predictor.LoopMapBackend", FakeLoopMap)
    monkeypatch.setattr(FakeLoopMap, "loads", 0)
    monkeypatch.setattr("monopriors.models.multiview.dmap_refinement.DMapRefiner", FakeRefiner)
    return MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", device="cuda", local_files_only=True))


def _refiner(predictor: MultiviewPredictor) -> FakeRefiner:
    assert isinstance(predictor.backend, DMapBackend) and isinstance(predictor.backend.refiner, FakeRefiner)
    return predictor.backend.refiner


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


def test_the_photos_keep_their_own_colours(predictor: MultiviewPredictor) -> None:
    photos = list(np.random.default_rng(0).integers(100, 120, size=(2, 96, 128, 3), dtype=np.uint8))

    for photo, prediction in zip(photos, predictor(photos), strict=True):
        np.testing.assert_array_equal(prediction.rgb_image, photo)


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

    assert _refiner(predictor).focals == ["shared", "per-photo"]


@pytest.mark.parametrize(("focal", "cameras"), [("shared", 1), ("per-photo", 3)])
def test_dmap_solves_one_focal_length_per_camera_or_one_for_all(focal: DMapFocal, cameras: int) -> None:
    from dmap.pipeline.image_source import PhotoInfo
    from dmap.pipeline.resolution import resolve_scene

    photos = {f"{index}.bmp": PhotoInfo((128, 96), ("", 0.0, 0.0, 0.0)) for index in range(3)}

    scene = resolve_scene(dmap_config(focal), photos)

    assert len(set(scene.photos.labels)) == cameras


@pytest.mark.parametrize("focal", ["shared", "per-photo"])
def test_ordinary_photos_keep_dmaps_own_memory_settings(focal: DMapFocal) -> None:
    """The smaller cache is for the calibration of a rig, which runs DMap once for each timestamp."""
    assert dmap_config(focal).compute == Compute()


class SmallCard:
    """A GPU with 3.5 GiB free, of which the loaded models take 2 GiB: the real memory plan, without models or kernels.

    DMap plans 3 photos of this shape with the models on the GPU and 60 with offloading, and it refuses 120.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.loads: list[tuple[str, ...]] = []
        self.trunk: LoopMapWithStart = object.__new__(LoopMapWithStart)
        torch.nn.Module.__init__(self.trunk)
        self.trunk.weights = torch.nn.Parameter(torch.empty(2 << 30, dtype=torch.uint8, device="meta"), requires_grad=False)
        self.error = ValueError("No overlap")
        self.free_disk = 1 << 40
        checkpoint = tmp_path / "checkpoint"
        checkpoint.touch()
        monkeypatch.setattr(dmap_refinement, "checkpoint_files", lambda **_: CheckpointFiles(checkpoint, checkpoint, checkpoint))
        monkeypatch.setattr(dmap_refinement, "cuda_arch", lambda _device: None)
        monkeypatch.setattr(dmap_refinement, "prepare_lowering", lambda _arch: None)
        monkeypatch.setattr(dmap_refinement, "load_front_end", self.load_front_end)
        monkeypatch.setattr(dmap_refinement, "matched_inputs", self.matched_inputs)
        monkeypatch.setattr("dmap.pipeline.scene.device_free_bytes", lambda _device: int(3.5 * 2**30) - (2 << 30) * len(self.refiner._models))
        monkeypatch.setattr("dmap.pipeline.scene.shutil.disk_usage", lambda _path: SimpleNamespace(free=self.free_disk))
        self.refiner = DMapRefiner(local_files_only=True)

    def load_front_end(self, pipeline: PipelinePreset, *, trunk_weights: Path, held: dict[object, object], **_: object) -> FrontEnd:
        assert trunk_weights.exists()
        if pipeline.trunk_numerics not in held:
            held.clear()
            held[pipeline.trunk_numerics] = self.trunk
            self.loads.append(pipeline.trunk_numerics)
        return FrontEnd(self.trunk, matcher=Mock(), refiner=Mock())

    def matched_inputs(self, *_: object) -> None:
        self.trunk.start = _start([0.0, 1.0])
        raise self.error

    def reconstruct(self, photos: int) -> SceneGeometry:
        return self.refiner([np.zeros((96, 128, 3), np.uint8)] * photos, focal="per-photo")


@pytest.fixture
def small_card(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SmallCard:
    return SmallCard(monkeypatch, tmp_path)


def test_loaded_models_do_not_count_against_the_memory_that_dmap_plans_for_them(small_card: SmallCard) -> None:
    small_card.reconstruct(photos=3)
    small_card.reconstruct(photos=3)
    assert small_card.loads == [("asap3r", "lean")]

    small_card.reconstruct(photos=60)
    small_card.reconstruct(photos=60)
    assert small_card.loads[1:] == [("asap3r", "lean", "offload")]


def test_the_backend_needs_no_disk_for_the_files_that_only_dmaps_cli_writes(small_card: SmallCard) -> None:
    small_card.free_disk = 0

    small_card.reconstruct(photos=3)


def test_too_many_photos_for_the_gpu_are_refused_with_the_way_out(small_card: SmallCard) -> None:
    for _ in range(2):
        with pytest.raises(UnsupportedPhotosError, match="120 photos need about .* use fewer photos"):
            small_card.reconstruct(photos=120)
        small_card.reconstruct(photos=3)


def test_unloaded_models_come_back_on_the_next_call(small_card: SmallCard) -> None:
    small_card.reconstruct(photos=3)
    small_card.refiner.unload()
    assert not small_card.refiner._models

    small_card.reconstruct(photos=3)
    assert len(small_card.loads) == 2


def test_loopmaps_geometry_does_not_outlive_a_failed_call(small_card: SmallCard) -> None:
    small_card.error = ValueError("out of memory")

    with pytest.raises(ValueError, match="out of memory"):
        small_card.reconstruct(photos=3)

    assert small_card.trunk.start is None


def test_a_rig_whose_photo_size_changes_is_refused_by_timestamp_and_camera(small_card: SmallCard) -> None:
    large, small = np.zeros((96, 128, 3), np.uint8), np.zeros((48, 64, 3), np.uint8)

    with pytest.raises(ValueError, match="timestamp 1, camera 1 is 64x48, but 128x96 at timestamp 0"):
        small_card.refiner.calibrate_rig([[large, large], [large, small]])

    assert small_card.loads == []


def test_the_trunk_keeps_loopmaps_geometry_off_the_gpu(small_card: SmallCard, monkeypatch: pytest.MonkeyPatch) -> None:
    from dmap.matcher.backends.loopmap import LoopMap
    from dmap.pipeline.frontend import InitGeometry, TrunkTokens

    geometry = InitGeometry(torch.eye(4).tile(2, 1, 1), torch.eye(3).tile(2, 1, 1), torch.ones(2, 24, 32), torch.ones(2, 24, 32))
    monkeypatch.setattr(LoopMap, "run", lambda *_args, **_kwargs: (object.__new__(TrunkTokens), geometry))

    small_card.trunk.run(torch.zeros(2, 3, 24, 32))

    start = small_card.trunk.start
    assert start is not None
    assert start.depth.shape == (2, 24, 32) and not start.refined.any()


@pytest.mark.parametrize(
    ("shapes", "error", "reason"),
    [
        ([(96, 128)], None, "at least two photos"),
        ([(96, 128), (128, 96)], None, "different shapes"),
        ([(96, 128), (72, 128)], None, "different shapes"),
        ([(96, 128)] * 2, UnsupportedPhotosError("60 photos need about 3.3 GiB GPU"), "60 photos need about 3.3 GiB GPU"),
        ([(96, 128)] * 2, torch.OutOfMemoryError("CUDA out of memory"), "too little free memory"),
    ],
)
def test_a_set_that_dmap_cannot_refine_gets_loopmaps_own_result_and_the_reason(
    predictor: MultiviewPredictor, capsys: pytest.CaptureFixture[str], shapes: list[tuple[int, int]], error: Exception | None, reason: str
) -> None:
    refiner = _refiner(predictor)
    refiner.error = error

    predictions = predictor([np.zeros((*shape, 3), np.uint8) for shape in shapes])

    assert [prediction.depth_map.shape for prediction in predictions] == shapes
    assert all((prediction.depth_map == 1.0).all() for prediction in predictions)
    assert [prediction.camera_refined for prediction in predictions] == [False] * len(shapes)
    note = refinement_note(predictions)
    assert note.startswith("LoopMap only: ") and reason in note
    assert note in capsys.readouterr().out
    assert refiner.unloads == 1  # LoopMap must fit where DMap did not


def test_after_a_set_for_loopmap_the_next_one_is_refined_again(predictor: MultiviewPredictor) -> None:
    photo = np.zeros((96, 128, 3), np.uint8)

    predictor([photo])
    predictor([photo])
    assert FakeLoopMap.loads == 1

    predictions = predictor([photo, photo])
    assert [prediction.camera_refined for prediction in predictions] == [True, True]
    assert refinement_note(predictions) == ""
    assert isinstance(predictor.backend, DMapBackend) and predictor.backend._loopmap is None


def test_no_photos_are_an_error_as_with_loopmap(predictor: MultiviewPredictor) -> None:
    with pytest.raises(ValueError):
        predictor([])


def test_another_error_is_not_hidden(predictor: MultiviewPredictor) -> None:
    _refiner(predictor).error = ValueError("a bug")

    with pytest.raises(ValueError, match="a bug"):
        predictor([np.zeros((96, 128, 3), np.uint8)] * 2)


def test_dmaps_no_overlap_error_starts_with_the_words_the_backend_looks_for() -> None:
    from dmap.pipeline.reconstruct import connected

    with pytest.raises(ValueError, match="^No overlap"):
        connected(["a", "b"], np.array([[0, 1]]), np.array([False]), print, "weak matches")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_machine_without_a_gpu_is_told_to_use_loopmap(monkeypatch: pytest.MonkeyPatch, device: Literal["cpu", "cuda"]) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    with pytest.raises(BackendUnavailableError, match="CUDA.*model-name loopmap"):
        MultiviewPredictor(MultiviewPredictorConfig(device=device))


def test_missing_weights_name_the_way_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(repo_id: str, *_args: object, **_kwargs: object) -> str:
        raise LocalEntryNotFoundError(f"{repo_id} is not in the local cache")

    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("monopriors.models.multiview.dmap_refinement.hf_hub_download", missing)

    with pytest.raises(CheckpointUnavailableError, match="facebook/loopmap is not in the local cache.*model-name loopmap.*model-name vggt"):
        MultiviewPredictor(MultiviewPredictorConfig(model_name="dmap", device="cuda", local_files_only=True))


def test_a_missing_matching_refiner_is_named_too(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("monopriors.models.multiview.dmap_refinement.hf_hub_download", lambda *_args, **_kwargs: str(tmp_path / "checkpoint"))
    monkeypatch.setattr("torch.hub.get_dir", lambda: str(tmp_path))
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)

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
def test_photos_that_dmap_cannot_refine_keep_loopmaps_result(cuda_predictor: MultiviewPredictor) -> None:
    photo, other = (np.ascontiguousarray(_texture(seed)[:, :640]) for seed in (0, 1))
    sets = {"no two photos overlap": [photo, other], "one spot": [photo, photo], "different shapes": [photo, other[:, :480]], "two photos": [photo]}

    for reason, photos in sets.items():
        predictions = cuda_predictor(photos)
        assert reason in refinement_note(predictions)
        assert [prediction.camera_refined for prediction in predictions] == [False] * len(photos)
        medians = [float(np.median(prediction.depth_map)) for prediction in predictions]
        assert max(medians) < 3.0 * min(medians)


@integration
@requires_cuda
def test_the_backend_gives_its_gpu_memory_back_and_can_be_used_again(cuda_predictor: MultiviewPredictor) -> None:
    views = [np.ascontiguousarray(_texture(0)[:, x : x + 640]) for x in (0, 40)]
    first = cuda_predictor(views)
    loaded = torch.cuda.memory_allocated()
    backend = cuda_predictor.backend
    assert isinstance(backend, DMapBackend)

    backend.refiner.unload()

    assert loaded - torch.cuda.memory_allocated() > 5 * 2**30
    for before, after in zip(first, cuda_predictor(views), strict=True):
        np.testing.assert_allclose(after.depth_map, before.depth_map, rtol=1e-2)


@integration
@requires_cuda
def test_the_solver_measures_the_cublas_workspace_that_torch_2_12_does_not_report() -> None:
    """Recipe patch 0002; only sets above about 73 photos reach it."""
    from dsolve.runtime.extern.internals import cublas_call_bytes, cublas_workspace_bytes

    torch.cuda.init()
    size = cublas_workspace_bytes()
    assert size > 0
    assert cublas_call_bytes(torch.device("cuda", 0)) in (0, size)
