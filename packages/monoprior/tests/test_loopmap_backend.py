"""Contract tests for the LoopMap multi-view backend, with a fake ``LoopMapper``."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import pytest
import torch
from conftest import integration, requires_cuda
from huggingface_hub import try_to_load_from_cache

pytest.importorskip("loopmap", reason="LoopMap is installed only in the monoprior environments")

from loopmap import LoopMapper, LoopResult, Reconstruction  # noqa: E402
from loopmap.models.accelerated import schedule  # noqa: E402

from monopriors.models.multiview.loopmap_precision import loopmap_in_fp16  # noqa: E402
from monopriors.models.multiview.multiview_predictor import (  # noqa: E402
    LOOPMAP_CHECKPOINT_REVISION,
    LOOPMAP_REPO_ID,
    LoopMapConfig,
    LoopMapPrecision,
    MultiviewPredictor,
    MultiviewPredictorConfig,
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


class Switch:
    """Stands in for ``torch.backends.cuda.matmul``; `fails_once` raises after the next change, as an interrupt would."""

    def __init__(self, accumulation: bool) -> None:
        self.accumulation: bool = accumulation
        self.fails_once: bool = False

    @property
    def allow_fp16_accumulation(self) -> bool:
        return self.accumulation

    @allow_fp16_accumulation.setter
    def allow_fp16_accumulation(self, value: bool) -> None:
        self.accumulation = value
        if self.fails_once:
            self.fails_once = False
            raise KeyboardInterrupt


@pytest.fixture(params=[False, True], ids=["accumulation off before", "accumulation on before"])
def switch(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Switch:
    fake = Switch(request.param)
    monkeypatch.setattr(torch.backends.cuda, "matmul", fake)
    return fake


def _dtype() -> torch.dtype | None:
    """What LoopMap's Triton path computes in when this thread calls it."""
    return schedule.device_compute_dtype(torch.device("cpu"))


@pytest.mark.parametrize("error", [None, RuntimeError, KeyboardInterrupt])
def test_fp16_ends_with_the_call(switch: Switch, error: type[BaseException] | None) -> None:
    before, own_choice, own_dtype = switch.accumulation, schedule.device_compute_dtype, _dtype()

    with nullcontext() if error is None else pytest.raises(error), loopmap_in_fp16():
        assert _dtype() is torch.float16 and switch.accumulation
        if error is not None:
            raise error

    assert schedule.device_compute_dtype is own_choice and _dtype() is own_dtype
    assert switch.accumulation is before


def test_an_interrupt_while_fp16_starts_leaves_nothing_behind(switch: Switch) -> None:
    before, own_choice = switch.accumulation, schedule.device_compute_dtype
    switch.fails_once = True

    with pytest.raises(KeyboardInterrupt), loopmap_in_fp16():
        pytest.fail("the call must not start")

    assert schedule.device_compute_dtype is own_choice and switch.accumulation is before


def test_two_fp16_calls_that_overlap_leave_nothing_behind(switch: Switch) -> None:
    """The first to start ends first, so neither may put back what it found."""
    before, own_choice = switch.accumulation, schedule.device_compute_dtype
    first, second = loopmap_in_fp16(), loopmap_in_fp16()
    with ThreadPoolExecutor(1) as one, ThreadPoolExecutor(1) as other:
        one.submit(first.__enter__).result()
        other.submit(second.__enter__).result()
        one.submit(first.__exit__, None, None, None).result()
        assert other.submit(_dtype).result() is torch.float16 and switch.accumulation
        other.submit(second.__exit__, None, None, None).result()

    assert schedule.device_compute_dtype is own_choice and switch.accumulation is before


def test_a_bf16_call_beside_an_fp16_call_keeps_loopmaps_own_choice(switch: Switch) -> None:
    own_dtype = _dtype()

    with loopmap_in_fp16(), ThreadPoolExecutor(1) as other:
        assert other.submit(_dtype).result() is own_dtype
        assert _dtype() is torch.float16


@integration
@requires_cuda
def test_fp16_is_close_to_bf16_and_bf16_stays_the_same_to_the_last_bit(monkeypatch: pytest.MonkeyPatch) -> None:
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
    accumulation_before = torch.backends.cuda.matmul.allow_fp16_accumulation
    config = MultiviewPredictorConfig(model_name="loopmap", device="cuda", local_files_only=True)
    predictor = MultiviewPredictor(config)

    def run(precision: LoopMapPrecision) -> list[np.ndarray]:
        """Depth, mask, poses and intrinsics of both views."""
        products.clear()
        predictor.config = replace(config, loopmap=LoopMapConfig(precision=precision))
        views = predictor(_shifted_views(), preprocessing_mode="crop")
        assert products == {torch.float16 if precision == "fp16" else torch.bfloat16}
        cameras = [view.pinhole_param for view in views]
        return [
            np.stack([view.depth_map for view in views]),
            np.stack([view.valid_mask for view in views]),
            np.stack([camera.extrinsics.world_T_cam for camera in cameras]),
            np.stack([camera.intrinsics.k_matrix for camera in cameras]),
        ]

    try:
        bf16, fp16, bf16_again, fp16_again = run("bf16"), run("fp16"), run("bf16"), run("fp16")
    finally:
        predictor.close()

    for before, after in zip(bf16 + fp16, bf16_again + fp16_again, strict=True):
        np.testing.assert_array_equal(before, after)
    assert torch.backends.cuda.matmul.allow_fp16_accumulation == accumulation_before
    depth, reference = (result[0] / np.median(result[0]) for result in (fp16, bf16))  # LoopMap's scale is arbitrary
    assert 0.0 < np.median(np.abs(depth / reference - 1.0)) < 0.01
    np.testing.assert_allclose(fp16[2][:, :3, :3], bf16[2][:, :3, :3], atol=0.01)
    np.testing.assert_allclose(fp16[3][:, 0, 0], bf16[3][:, 0, 0], rtol=0.01)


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
