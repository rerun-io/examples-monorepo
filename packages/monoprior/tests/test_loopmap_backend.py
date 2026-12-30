"""Contract tests for the LoopMap multi-view backend, with a fake ``LoopMapper``."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import integration, requires_cuda
from huggingface_hub import try_to_load_from_cache

pytest.importorskip("loopmap", reason="LoopMap is installed only in the monoprior environments")

from loopmap import LoopMapper, LoopResult, Reconstruction  # noqa: E402

from monopriors.models.multiview.multiview_predictor import (  # noqa: E402
    LOOPMAP_CHECKPOINT_REVISION,
    LOOPMAP_REPO_ID,
    LoopMapConfig,
    MultiviewPredictor,
    MultiviewPredictorConfig,
    loopmap_in_fp16,
)

FAKE_ADAPTIVE_STOP_PASS: int = 3
"""The pass at which the fake's adaptive rule fires."""


class FakeLoopMapper(LoopMapper):
    """Two cameras looking down +Z; camera 1 sits at x = <passes run>, so the pose shows the pass count.

    The scene is a fronto-parallel plane with a depth step in the middle of each image (2 m left, 4 m right).
    """

    def __init__(self) -> None:
        self.model = torch.nn.Identity()
        self.load_kwargs: dict[str, object] = {}
        self.image_shapes: list[tuple[int, ...]] = []

    def loop(self, images: torch.Tensor | None = None, **kwargs: object) -> LoopResult:
        assert images is not None
        self.image_shapes.append(tuple(images.shape))
        max_steps = kwargs["max_steps"]
        assert isinstance(max_steps, int)
        adaptive = kwargs.get("adaptive_stopping") is not False
        stop_step: int = min(FAKE_ADAPTIVE_STOP_PASS, max_steps) if adaptive else max_steps

        num_cams, _, height, width = images.shape
        intrinsics = torch.tensor([[400.0, 0.0, (width - 1) / 2.0], [0.0, 400.0, (height - 1) / 2.0], [0.0, 0.0, 1.0]])
        camera_to_world = torch.eye(4).repeat(num_cams, 1, 1)
        camera_to_world[1, 0, 3] = float(stop_step)
        depth = torch.full((num_cams, height, width), 2.0)
        depth[..., width // 2 :] = 4.0
        v, u = torch.meshgrid(torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij")
        rays = torch.stack([(u - intrinsics[0, 2]) / 400.0, (v - intrinsics[1, 2]) / 400.0, torch.ones_like(u)], dim=-1)
        camera_points = rays[None] * depth[..., None]
        points = torch.einsum("vij,vhwj->vhwi", camera_to_world[:, :3, :3], camera_points) + camera_to_world[:, None, None, :3, 3]
        reconstruction = Reconstruction(camera_to_world, intrinsics.repeat(num_cams, 1, 1), depth, points, stop_step)
        return LoopResult({stop_step: reconstruction}, stop_step, adaptive and stop_step < max_steps, stop_step, [])


@pytest.fixture
def fake_mapper(monkeypatch: pytest.MonkeyPatch) -> FakeLoopMapper:
    mapper = FakeLoopMapper()

    def load(_cls: type[LoopMapper], repo_id: str, **kwargs: object) -> FakeLoopMapper:
        assert repo_id == LOOPMAP_REPO_ID
        mapper.load_kwargs = kwargs
        return mapper

    def keep_poses(poses: np.ndarray, *, method: str, center_method: str) -> tuple[np.ndarray, np.ndarray]:
        assert method == "up"
        return poses[:, :3, :], np.eye(4)

    monkeypatch.setattr(LoopMapper, "from_pretrained", classmethod(load))
    monkeypatch.setattr("monopriors.models.multiview.multiview_predictor.auto_orient_and_center_poses", keep_poses)
    return mapper


def _rgb_pair(height: int = 96, width: int = 128) -> list[np.ndarray]:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    return [rgb, rgb.copy()]


def _shifted_views() -> list[np.ndarray]:
    texture = np.random.default_rng(0).integers(0, 256, size=(240, 400, 3), dtype=np.uint8)
    return [np.ascontiguousarray(texture[:, :320]), np.ascontiguousarray(texture[:, 40:360])]


def test_loopmap_loads_the_pinned_checkpoint_and_runs_four_passes_by_default(fake_mapper: FakeLoopMapper) -> None:
    predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cpu", local_files_only=True))

    predictions = predictor(_rgb_pair(), preprocessing_mode="crop", center_method="none")

    assert fake_mapper.load_kwargs["revision"] == LOOPMAP_CHECKPOINT_REVISION
    assert fake_mapper.load_kwargs["local_files_only"] is True
    # 4:3 input at LoopMap's 512 px long side and patch 16.
    assert fake_mapper.image_shapes == [(2, 3, 384, 512)]
    # Camera 1 is at x = 4 in the world, so the world origin is at x = -4 in its frame.
    np.testing.assert_allclose(predictions[1].pinhole_param.extrinsics.cam_t_world, [-4.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(predictions[0].pinhole_param.extrinsics.cam_t_world, [0.0, 0.0, 0.0], atol=1e-5)


def test_loopmap_adaptive_stopping_is_opt_in_and_bounded_by_the_loop_count(fake_mapper: FakeLoopMapper) -> None:
    config = MultiviewPredictorConfig(
        model_name="loopmap", device="cpu", loopmap=LoopMapConfig(loops=8, adaptive_stopping=True)
    )

    predictions = MultiviewPredictor(config)(_rgb_pair(), preprocessing_mode="crop")

    np.testing.assert_allclose(predictions[1].pinhole_param.extrinsics.cam_t_world, [-3.0, 0.0, 0.0], atol=1e-5)


def test_loopmap_principal_point_maps_to_the_image_centre(fake_mapper: FakeLoopMapper) -> None:
    """LoopMap puts the first pixel centre at (0, 0); our pinholes put it at (0.5, 0.5)."""
    predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cpu"))

    intrinsics = predictor(_rgb_pair(), preprocessing_mode="crop")[0].pinhole_param.intrinsics

    assert (intrinsics.cx, intrinsics.cy) == pytest.approx((64.0, 48.0))
    assert intrinsics.fl_x == pytest.approx(100.0)


def test_loopmap_has_no_confidence_and_masks_depth_edges(fake_mapper: FakeLoopMapper) -> None:
    predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cpu"))

    prediction = predictor(_rgb_pair(), preprocessing_mode="crop")[0]

    assert prediction.confidence_mask is None
    assert prediction.valid_mask is not None
    assert prediction.valid_mask.shape == (96, 128)
    # The 2 m / 4 m step lands on column 64 of the 128 px image; the planes on either side stay.
    np.testing.assert_array_equal(np.flatnonzero(~prediction.valid_mask.all(axis=0)), [64])
    assert not prediction.valid_mask[:, 64].any()


@integration
@requires_cuda
def test_loopmap_checkpoint_reconstructs_a_shifted_view_pair_on_cuda() -> None:
    checkpoint = try_to_load_from_cache(LOOPMAP_REPO_ID, "model.safetensors", revision=LOOPMAP_CHECKPOINT_REVISION)
    if not isinstance(checkpoint, str):
        pytest.skip(f"{LOOPMAP_REPO_ID}@{LOOPMAP_CHECKPOINT_REVISION} is not in the Hugging Face cache (gated; hf download it)")
    views = _shifted_views()
    predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cuda", local_files_only=True))
    try:
        predictions = predictor(views, preprocessing_mode="crop")
    finally:
        predictor.close()

    assert [prediction.depth_map.shape for prediction in predictions] == [(240, 320), (240, 320)]
    assert all(prediction.confidence_mask is None for prediction in predictions)
    for prediction in predictions:
        assert prediction.valid_mask is not None
        assert prediction.valid_mask.mean() > 0.5
        assert np.isfinite(prediction.depth_map).all() and (prediction.depth_map > 0).all()
    camera_distance = np.linalg.norm(
        predictions[0].pinhole_param.extrinsics.world_t_cam - predictions[1].pinhole_param.extrinsics.world_t_cam
    )
    assert camera_distance > 1e-3


@pytest.mark.parametrize("accumulation_before", [False, True])
def test_fp16_holds_only_inside_the_call(accumulation_before: bool) -> None:
    """The accumulation switch is one for the whole process, and other models' FP16 products would change with it."""
    from loopmap.models.accelerated import schedule

    matmul = torch.backends.cuda.matmul
    own_choice = schedule.device_compute_dtype
    default: bool = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = accumulation_before
    try:
        with pytest.raises(RuntimeError, match="out of memory"), loopmap_in_fp16():
            assert schedule.device_compute_dtype(torch.device("cuda")) is torch.float16
            assert matmul.allow_fp16_accumulation is True
            raise RuntimeError("out of memory")

        assert matmul.allow_fp16_accumulation is accumulation_before
        assert schedule.device_compute_dtype is own_choice
    finally:
        matmul.allow_fp16_accumulation = default


@integration
@requires_cuda
def test_fp16_gives_the_depth_and_cameras_of_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    from loopmap.models.accelerated import fused_ops

    checkpoint = try_to_load_from_cache(LOOPMAP_REPO_ID, "model.safetensors", revision=LOOPMAP_CHECKPOINT_REVISION)
    if not isinstance(checkpoint, str):
        pytest.skip(f"{LOOPMAP_REPO_ID}@{LOOPMAP_CHECKPOINT_REVISION} is not in the Hugging Face cache (gated; hf download it)")
    products: set[torch.dtype] = set()
    linear = fused_ops.linear_bf16

    def recorded(x: torch.Tensor, layer: torch.nn.Linear) -> torch.Tensor:
        products.add(x.dtype)
        return linear(x, layer)

    monkeypatch.setattr(fused_ops, "linear_bf16", recorded)
    config = MultiviewPredictorConfig(model_name="loopmap", device="cuda", local_files_only=True)
    predictor = MultiviewPredictor(config)
    depth: dict[str, np.ndarray] = {}
    focal: dict[str, float] = {}
    try:
        for precision, dtype in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
            products.clear()
            predictor.config = replace(config, loopmap=LoopMapConfig(precision=precision))
            predictions = predictor(_shifted_views(), preprocessing_mode="crop")
            assert products == {dtype}
            metric_free: np.ndarray = np.stack([prediction.depth_map for prediction in predictions])
            depth[precision] = metric_free / np.median(metric_free)  # LoopMap's scale is arbitrary
            focal[precision] = predictions[0].pinhole_param.intrinsics.fl_x
    finally:
        predictor.close()

    assert torch.backends.cuda.matmul.allow_fp16_accumulation is False
    assert np.median(np.abs(depth["fp16"] / depth["bf16"] - 1.0)) < 0.01
    assert focal["fp16"] == pytest.approx(focal["bf16"], rel=0.01)


def test_loopmap_warns_when_auto_acceleration_falls_back_from_triton(
    fake_mapper: FakeLoopMapper, capsys: pytest.CaptureFixture[str]
) -> None:
    from loopmap import AcceleratedInference

    fake_mapper.model.accelerated_inference = AcceleratedInference(backend="pytorch")

    with pytest.warns(RuntimeWarning, match="pixi run"):
        MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cuda"))

    assert "resolved to backend 'pytorch'" in capsys.readouterr().out


def test_loopmap_on_triton_loads_without_a_warning(fake_mapper: FakeLoopMapper, recwarn: pytest.WarningsRecorder) -> None:
    from loopmap import AcceleratedInference

    fake_mapper.model.accelerated_inference = AcceleratedInference(backend="triton")

    MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cuda"))

    assert not [warning for warning in recwarn if issubclass(warning.category, RuntimeWarning)]


def test_missing_gated_checkpoint_names_the_repo_and_the_way_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(_cls: type[LoopMapper], repo_id: str, **_kwargs: object) -> LoopMapper:
        raise LocalEntryNotFoundError(f"{repo_id} is not in the local cache")

    monkeypatch.setattr(LoopMapper, "from_pretrained", classmethod(missing))

    with pytest.raises(RuntimeError, match="gated") as raised:
        MultiviewPredictor(MultiviewPredictorConfig(model_name="loopmap", device="cpu", local_files_only=True))

    message = str(raised.value)
    assert LOOPMAP_REPO_ID in message
    assert "model-name vggt" in message
