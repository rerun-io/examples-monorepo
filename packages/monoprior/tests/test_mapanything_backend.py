"""Contract tests for the MapAnything multi-view backend: metric cameras and depth, with or without known cameras."""

from typing import Any

import numpy as np
import pytest
import torch
from conftest import integration, requires_cuda
from jaxtyping import Float64, UInt8
from numpy import ndarray

pytest.importorskip("mapanything", reason="MapAnything is installed only in the monoprior environments")

from monopriors.models.multiview.mapanything_model import MapAnythingModel, crop_box, shared_size  # noqa: E402
from monopriors.models.multiview.multiview_predictor import (  # noqa: E402
    BACKENDS,
    CheckpointUnavailableError,
    KnownCameras,
    MultiviewPredictor,
    MultiviewPredictorConfig,
)


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [([(1024, 768)] * 2, (518, 392)), ([(1440, 1920)], (392, 518)), ([(1920, 1080), (1000, 1000)], (518, 378)), ([(600, 600)], (518, 518)), ([(4000, 100)], (518, 14))],
)
def test_all_photos_share_one_grid_of_their_mean_shape(sizes: list[tuple[int, int]], expected: tuple[int, int]) -> None:
    assert shared_size(sizes) == expected


def test_a_photo_is_cropped_in_its_centre_to_the_shared_shape() -> None:
    assert crop_box((1000, 500), 1.0) == (250, 0, 750, 500)
    assert crop_box((500, 1000), 1.0) == (0, 250, 500, 750)
    assert crop_box((1036, 784), 518 / 392) == (0, 0, 1036, 784)


class FakeMapAnything:
    """Every photo at 3 m, a focal length of 400 px on the model's grid, one metre from photo to photo, no confidence below 1."""

    def __init__(self) -> None:
        self.views: list[dict[str, Any]] = []

    def infer(self, views: list[dict[str, Any]], **_options: object) -> list[dict[str, torch.Tensor]]:
        self.views = views
        answers: list[dict[str, torch.Tensor]] = []
        for index, view in enumerate(views):
            _, _, h, w = view["img"].shape
            pose = torch.eye(4)
            pose[0, 3] = float(index)
            mask = torch.ones((1, h, w, 1), dtype=torch.bool)
            mask[:, 0] = False
            K = torch.tensor([[[400.0, 0.0, w / 2 - 0.5], [0.0, 400.0, h / 2 - 0.5], [0.0, 0.0, 1.0]]])
            answers.append(dict(depth_z=torch.full((1, h, w, 1), 3.0) * mask, mask=mask, conf=torch.ones((1, h, w)), intrinsics=K, camera_poses=pose[None]))
        return answers

    def to(self, _device: str) -> "FakeMapAnything":
        return self


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeMapAnything:
    model = FakeMapAnything()
    monkeypatch.setattr(MapAnythingModel, "load", staticmethod(lambda *, device, local_files_only: model))
    return model


@pytest.fixture
def predictor(fake: FakeMapAnything) -> MultiviewPredictor:
    return MultiviewPredictor(MultiviewPredictorConfig(model_name="mapanything", device="cpu", local_files_only=True))


def _photo(width: int = 1000, height: int = 500) -> UInt8[ndarray, "h w 3"]:
    return np.random.default_rng(0).integers(0, 255, (height, width, 3), np.uint8)


def test_the_backend_is_metric_and_takes_known_cameras() -> None:
    assert BACKENDS["mapanything"].metric and BACKENDS["mapanything"].takes_known_cameras
    assert not any(backend.metric or backend.takes_known_cameras for name, backend in BACKENDS.items() if name != "mapanything")


def test_a_prediction_covers_the_whole_photo_and_has_no_depth_outside_the_models_crop(predictor: MultiviewPredictor) -> None:
    photos = [_photo(), _photo(500, 500)]  # mean shape 1.5: a 518 x 350 grid
    boxes = [(130, 0, 870, 500), (0, 81, 500, 419)]
    predictions = predictor(photos)

    for photo, (left, top, right, bottom), prediction in zip(photos, boxes, predictions, strict=True):
        height, width = photo.shape[:2]
        assert prediction.depth_map.shape == (height, width)
        np.testing.assert_array_equal(prediction.rgb_image, photo)
        assert prediction.valid_mask is not None and prediction.confidence_mask is not None
        inside = np.zeros((height, width), bool)
        inside[top + 2 : bottom, left:right] = True  # the model finds nothing in its first row
        assert prediction.valid_mask[inside].all() and not prediction.valid_mask[:, :left].any() and not prediction.valid_mask[:top].any()
        assert not prediction.confidence_mask[:, :left].any()
        np.testing.assert_allclose(prediction.depth_map[prediction.valid_mask], 3.0)
        intrinsics = prediction.pinhole_param.intrinsics
        assert (intrinsics.width, intrinsics.height) == (width, height)
        assert (intrinsics.cx, intrinsics.cy) == pytest.approx((width / 2, height / 2), abs=0.6)
        assert intrinsics.fl_x == pytest.approx(400 * (right - left) / 518, rel=1e-4)
    centres = [prediction.pinhole_param.extrinsics.world_t_cam for prediction in predictions]
    assert np.linalg.norm(centres[0] - centres[1]) == pytest.approx(1.0, abs=1e-5)


def test_known_cameras_reach_the_model_on_its_grid_and_the_result_stays_in_their_world(predictor: MultiviewPredictor, fake: FakeMapAnything) -> None:
    world_T_cam: Float64[ndarray, "2 4 4"] = np.tile(np.eye(4), (2, 1, 1))
    world_T_cam[:, :3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
    world_T_cam[:, :3, 3] = [[5, 6, 7], [5, 6, 6]]
    intrinsics: Float64[ndarray, "2 3 3"] = np.tile(np.array([[740.0, 0, 510], [0, 740, 250], [0, 0, 1]]), (2, 1, 1))

    predictions = predictor([_photo(), _photo()], known_cameras=KnownCameras(world_T_cam=world_T_cam, intrinsics=intrinsics))

    for view, pose in zip(fake.views, world_T_cam, strict=True):
        np.testing.assert_allclose(view["camera_poses"][0], pose)
        assert bool(view["is_metric_scale"][0])
        box = crop_box((1000, 500), 518 / 252)
        width, height = box[2] - box[0], box[3] - box[1]
        expected = [740 * 518 / width, 740 * 252 / height, (510 - box[0]) * 518 / width - 0.5, (250 - box[1]) * 252 / height - 0.5]
        np.testing.assert_allclose(view["intrinsics"][0][[0, 1, 0, 1], [0, 1, 2, 2]], expected, rtol=1e-5)
    # The model answers in the first camera's frame: one metre to its right is one metre down the world's z axis here.
    centres = [prediction.pinhole_param.extrinsics.world_t_cam for prediction in predictions]
    np.testing.assert_allclose(centres, [[5, 6, 7], [5, 6, 6]], atol=1e-5)


def test_known_cameras_must_fit_the_photos(predictor: MultiviewPredictor) -> None:
    cameras = KnownCameras(world_T_cam=np.tile(np.eye(4), (1, 1, 1)), intrinsics=np.tile(np.eye(3), (1, 1, 1)))
    with pytest.raises(ValueError, match="2 photos but 1 known cameras"):
        predictor([_photo(), _photo()], known_cameras=cameras)


def test_each_photo_needs_its_own_intrinsics(predictor: MultiviewPredictor) -> None:
    for count in (1, 3):
        cameras = KnownCameras(world_T_cam=np.tile(np.eye(4), (2, 1, 1)), intrinsics=np.tile(np.eye(3), (count, 1, 1)))
        with pytest.raises(ValueError, match=f"2 photos but intrinsics for {count}"):
            predictor([_photo(), _photo()], known_cameras=cameras)


def test_missing_weights_name_the_way_out(monkeypatch: pytest.MonkeyPatch) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(*, device: str, local_files_only: bool) -> object:
        raise LocalEntryNotFoundError("not in the local cache")

    monkeypatch.setattr(MapAnythingModel, "load", staticmethod(missing))
    with pytest.raises(CheckpointUnavailableError, match="facebook/map-anything-apache"):
        MultiviewPredictor(MultiviewPredictorConfig(model_name="mapanything", device="cpu", local_files_only=True))


@integration
@requires_cuda
def test_known_cameras_set_the_scale_of_the_depth() -> None:
    """The same photos with the cameras twice as far apart: the depth has to follow."""
    import cv2

    try:
        predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name="mapanything", local_files_only=True))
    except CheckpointUnavailableError as error:
        pytest.skip(str(error))
    noise = np.random.default_rng(0).integers(0, 256, (60, 100, 3), np.uint8)
    texture = cv2.resize(noise, (800, 480), interpolation=cv2.INTER_CUBIC)
    photos = [np.ascontiguousarray(texture[:, x : x + 640]) for x in (0, 40, 80)]
    intrinsics: Float64[ndarray, "3 3 3"] = np.tile(np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]]), (3, 1, 1))
    medians: list[float] = []
    try:
        for step_m in (0.2, 0.4):
            world_T_cam: Float64[ndarray, "3 4 4"] = np.tile(np.eye(4), (3, 1, 1))
            world_T_cam[:, 0, 3] = [0.0, step_m, 2 * step_m]
            predictions = predictor(photos, known_cameras=KnownCameras(world_T_cam=world_T_cam, intrinsics=intrinsics))
            medians.append(float(np.median([np.median(p.depth_map[p.valid_mask]) for p in predictions])))
    finally:
        predictor.close()
    assert medians[0] == pytest.approx(600 * 0.2 / 40, rel=0.25)  # 40 px of shift at 600 px focal length: 3 m
    assert 1.5 < medians[1] / medians[0] < 3.0  # the cameras guide the model; it does not follow them exactly
