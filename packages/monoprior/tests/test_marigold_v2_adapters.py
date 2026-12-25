"""What Marigold V2's pixels mean: log depth to a pinhole scene, normal axes, albedo colour."""

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray
from torch import Tensor

from monopriors.models import marigold_v2 as marigold_v2_module
from monopriors.models.albedo import AlbedoPrediction, albedo_predictor_defaults, linear_to_srgb
from monopriors.models.marigold_v2 import MarigoldV2Output
from monopriors.models.metric_depth import MetricDepthPrediction
from monopriors.models.moge_v2.adapters import geometry_to_metric_prediction
from monopriors.models.moge_v2.predictor import MoGeV2GeometryOutput, MoGeV2TorchPredictor
from monopriors.models.relative_depth import RelativeDepthPrediction, relative_predictor_defaults
from monopriors.models.relative_depth.marigold_v2 import log_depths_to_relative
from monopriors.models.surface_normal import SurfaceNormalPrediction, normal_predictor_defaults
from monopriors.third_party.moge.model.v2 import MoGeModel

H, W = 96, 128
FOCAL_PX: float = 100.0


def slanted_wall() -> Float32[Tensor, "h w"]:
    """Metric depth of a wall from 1 m at the left to 8 m at the right, with a bump so that no two rows are equal."""
    x: Float32[Tensor, "h w"] = torch.linspace(0.0, 1.0, W).expand(H, W)
    y: Float32[Tensor, "h w"] = torch.linspace(0.0, 1.0, H)[:, None].expand(H, W)
    return torch.exp(x * math.log(8.0) + 0.1 * torch.sin(6.0 * y))


def as_pixels(depth: Float32[Tensor, "h w"], near: float, far: float) -> Float32[Tensor, "3 h w"]:
    """What the network gives for this depth: log depth mapped from [near, far] to [-1, 1]."""
    raw: Float32[Tensor, "h w"] = 2.0 * (depth.log() - math.log(near)) / math.log(far / near) - 1.0
    return raw.clamp(-1.0, 1.0).expand(3, H, W)


def moge_output(depth: Float32[Tensor, "h w"], surface: Bool[Tensor, "h w"] | None = None) -> MoGeV2GeometryOutput:
    mask: Float32[Tensor, "1 h w"] = torch.ones(1, H, W) if surface is None else surface.float()[None]
    points: Float32[Tensor, "1 h w 3"] = depth[None, ..., None].repeat(1, 1, 1, 3)
    return MoGeV2GeometryOutput(
        depth_bhw=points[..., 2],
        points_bhw3=points,
        normals_bhw3=torch.zeros(1, H, W, 3),
        mask_bhw=mask,
        intrinsics_b33=torch.tensor([[[FOCAL_PX / W, 0.0, 0.5], [0.0, FOCAL_PX / H, 0.5], [0.0, 0.0, 1.0]]]),
        metric_scale_b=torch.ones(1),
        shift_b=torch.zeros(1),
    )


def moge(depth: Float32[Tensor, "h w"], surface: Bool[Tensor, "h w"] | None = None) -> MetricDepthPrediction:
    return geometry_to_metric_prediction(moge_output(depth, surface))


def test_log_depth_becomes_the_true_depth_and_camera() -> None:
    depth: Float32[Tensor, "h w"] = slanted_wall()
    # MoGe-2 is wrong on a third of the photo; the line must follow the rest.
    moge_depth: Float32[Tensor, "h w"] = depth.clone()
    moge_depth[:32] *= 1.7
    prediction: RelativeDepthPrediction = log_depths_to_relative({"depth": as_pixels(depth, 0.5, 12.0)}, moge(moge_depth))["depth"]
    np.testing.assert_allclose(prediction.depth, depth.numpy(), rtol=0.01)
    np.testing.assert_allclose(prediction.K_33, [[FOCAL_PX, 0.0, W / 2], [0.0, FOCAL_PX, H / 2], [0.0, 0.0, 1.0]], rtol=1e-5)
    np.testing.assert_allclose(prediction.disparity, FOCAL_PX / depth.numpy(), rtol=0.02)


def test_sky_has_no_depth() -> None:
    surface: Bool[Tensor, "h w"] = torch.ones(H, W, dtype=torch.bool)
    surface[:20] = False
    depth: Float32[Tensor, "h w"] = slanted_wall()
    prediction: RelativeDepthPrediction = log_depths_to_relative({"depth": as_pixels(depth, 0.5, 12.0)}, moge(depth, surface))["depth"]
    assert prediction.confidence is not None
    np.testing.assert_array_equal(prediction.confidence, surface.numpy().astype(np.float32))
    assert np.isinf(prediction.depth[:20]).all() and np.isfinite(prediction.depth[20:]).all()
    assert (prediction.disparity[:20] == 0.0).all()


def test_both_depths_share_one_scale_when_moge_follows_the_scene_behind_the_glass() -> None:
    glass: Bool[Tensor, "h w"] = torch.zeros(H, W, dtype=torch.bool)
    glass[:, 40:] = True
    behind: Float32[Tensor, "h w"] = slanted_wall()
    pane: Float32[Tensor, "h w"] = 1.5 + 0.2 * torch.linspace(0.0, 1.0, H)[:, None].expand(H, W)
    front: Float32[Tensor, "h w"] = torch.where(glass, pane, behind)
    # Each output has its own range, and MoGe-2 sees through the glass, so the plain depth agrees with it only beside the glass.
    predictions: dict[MarigoldV2Output, RelativeDepthPrediction] = log_depths_to_relative(
        {"depth": as_pixels(front, 0.7, 6.0), "see_through_depth": as_pixels(behind, 0.5, 12.0)}, moge(behind)
    )
    np.testing.assert_allclose(predictions["see_through_depth"].depth, behind.numpy(), rtol=0.01)
    np.testing.assert_allclose(predictions["depth"].depth, front.numpy(), rtol=0.02)


def test_a_photo_without_surface_is_an_error() -> None:
    depth: Float32[Tensor, "h w"] = slanted_wall()
    with pytest.raises(ValueError, match="no surface"):
        log_depths_to_relative({"depth": as_pixels(depth, 0.5, 12.0)}, moge(depth, torch.zeros(H, W, dtype=torch.bool)))


def test_depths_that_disagree_everywhere_are_an_error() -> None:
    depth: Float32[Tensor, "h w"] = slanted_wall()
    with pytest.raises(ValueError, match="no common line"):  # nearer in one is farther in the other
        log_depths_to_relative({"depth": as_pixels(depth, 0.5, 12.0)}, moge(8.0 / depth))


@pytest.fixture
def fake_backbone(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The shared backbone without weights: fixed pixels, and a MoGe-2 that records the field of view it is given."""
    depth: Float32[Tensor, "h w"] = slanted_wall()
    pixels: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = {
        "depth": as_pixels(depth, 0.5, 12.0),
        "see_through_depth": as_pixels(depth, 0.4, 14.0),
        "normals": torch.tensor([0.0, 1.0, 1.0])[:, None, None].expand(3, H, W),
        "albedo": torch.tensor([-1.2, 0.0, 1.0])[:, None, None].expand(3, H, W),
    }
    seen: SimpleNamespace = SimpleNamespace(fov_x=[], loads=0, pixels=pixels, moge_depth=depth)

    def without_weights(self: MoGeV2TorchPredictor, **_: object) -> None:
        self.model = object.__new__(MoGeModel)

    def predict_geometry(self: MoGeV2TorchPredictor, rgb_bhw3: Tensor, *, fov_x: float | None = None) -> MoGeV2GeometryOutput:
        seen.fov_x.append(fov_x)
        return moge_output(seen.moge_depth)

    backbone: Any = object.__new__(marigold_v2_module.MarigoldV2)
    backbone.vae = SimpleNamespace(device=torch.device("cpu"))
    backbone._lock = marigold_v2_module.threading.RLock()
    backbone._moge = None
    backbone.predict_pixels = lambda rgb, outputs: {output: pixels[output] for output in outputs}

    def load(backend: str, precision: str) -> marigold_v2_module.MarigoldV2:
        seen.loads += 1
        return backbone

    monkeypatch.setattr(marigold_v2_module.MarigoldV2, "from_pretrained", load)
    monkeypatch.setattr("monopriors.models.moge_v2.adapters.rgb_to_cuda_batch", lambda rgb: torch.from_numpy(rgb)[None])
    monkeypatch.setattr(MoGeV2TorchPredictor, "__init__", without_weights)
    monkeypatch.setattr(MoGeV2TorchPredictor, "predict_geometry", predict_geometry)
    marigold_v2_module._shared_models.clear()
    return seen


RGB: UInt8[ndarray, "h w 3"] = np.zeros((H, W, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", ["marigold-v2", "marigold-v2-see-through", "moge-v2"])
def test_a_given_camera_is_kept_and_reaches_moge(fake_backbone: SimpleNamespace, name: str) -> None:
    K_33: Float32[ndarray, "3 3"] = np.array([[W / 2, 0.0, 60.0], [0.0, W / 2, 50.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    predictor = relative_predictor_defaults[name].setup(device="cuda")
    np.testing.assert_array_equal(predictor(RGB, K_33).K_33, K_33)
    assert fake_backbone.fov_x == [pytest.approx(90.0)]
    np.testing.assert_allclose(predictor(RGB, None).K_33[0, 0], FOCAL_PX, rtol=1e-5)
    assert fake_backbone.fov_x[1] is None


def test_see_through_depth_takes_its_scale_from_the_plain_depth(fake_backbone: SimpleNamespace) -> None:
    """MoGe-2 follows the glass over most of the photo; fitted alone, the scene behind it would shrink to the glass."""
    glass: Bool[Tensor, "h w"] = torch.zeros(H, W, dtype=torch.bool)
    glass[:, 40:] = True
    behind: Float32[Tensor, "h w"] = torch.where(glass, 5.0 * slanted_wall(), slanted_wall())
    pane: Float32[Tensor, "h w"] = 1.5 + 0.5 * torch.linspace(0.0, 1.0, H)[:, None].expand(H, W)
    room: Float32[Tensor, "h w"] = torch.where(glass, pane, slanted_wall())
    fake_backbone.moge_depth = room
    fake_backbone.pixels["depth"] = as_pixels(room, 0.5, 12.0)
    fake_backbone.pixels["see_through_depth"] = as_pixels(behind, 0.4, 60.0)
    prediction: RelativeDepthPrediction = relative_predictor_defaults["marigold-v2-see-through"].setup(device="cuda")(RGB, None)
    np.testing.assert_allclose(prediction.depth, behind.numpy(), rtol=0.02)


def test_all_adapters_share_one_backbone(fake_backbone: SimpleNamespace) -> None:
    predictors: list[object] = [
        relative_predictor_defaults["marigold-v2"].setup(device="cuda"),
        relative_predictor_defaults["marigold-v2-see-through"].setup(device="cuda"),
        normal_predictor_defaults["marigold-v2-normal"].setup(device="cuda"),
        albedo_predictor_defaults["marigold-v2-albedo"].setup(device="cuda"),
    ]
    assert len(predictors) == 4 and fake_backbone.loads == 1


def test_normals_are_unit_vectors_in_rdf(fake_backbone: SimpleNamespace) -> None:
    """The network gives x right, y up, z to the viewer; monoprior's MoGe-2 normals are x right, y down, z forward."""
    prediction: SurfaceNormalPrediction = normal_predictor_defaults["marigold-v2-normal"].setup(device="cuda")(RGB, None)
    np.testing.assert_allclose(prediction.normal_hw3[0, 0], [0.0, -math.sqrt(0.5), -math.sqrt(0.5)], atol=1e-6)
    assert prediction.confidence_hw1.shape == (H, W, 1)


def test_albedo_is_linear_and_shown_as_srgb(fake_backbone: SimpleNamespace) -> None:
    prediction: AlbedoPrediction = albedo_predictor_defaults["marigold-v2-albedo"].setup(device="cuda")(RGB)
    np.testing.assert_allclose(prediction.albedo_hw3[0, 0], [0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_array_equal(linear_to_srgb(prediction.albedo_hw3)[0, 0], [0, 188, 255])  # 50 % linear is sRGB 188
