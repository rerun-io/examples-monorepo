"""What the multi-view apps and the CLI send to the viewer: a bounded cloud in the photos' colours, and small pictures."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import rerun as rr
from rerun.chunk import RrdReader
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters

from monopriors.apis.multiview_geometry import MultiviewGeometryConfig, MultiviewGeometryResult
from monopriors.gradio_ui import _multiview_runtime, multiview_geometry_ui
from monopriors.gradio_ui._multiview_runtime import load_with_status
from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.multiview.multiview_predictor import (
    CheckpointUnavailableError,
    MultiviewPredictor,
    MultiviewPredictorCache,
    MultiviewPredictorConfig,
)
from monopriors.rr_logging_utils import MAX_DEPTH_SIDE, MAX_TEXTURE_SIDE, log_multiview_scene

RED: tuple[int, int, int] = (200, 30, 20)


def _prediction(index: int, height: int = 1080, width: int = 1920) -> MultiviewPred:
    """A red wall 2 units in front of a camera that stands ``index`` units to the right."""
    return MultiviewPred(
        cam_name=f"camera_{index}",
        rgb_image=np.full((height, width, 3), RED, dtype=np.uint8),
        depth_map=np.full((height, width), 2.0, dtype=np.float32),
        confidence_mask=None,
        pinhole_param=PinholeParameters(
            name=f"camera_{index}",
            intrinsics=Intrinsics(camera_conventions="RDF", fl_x=1500.0, fl_y=1500.0, cx=width / 2, cy=height / 2, width=width, height=height),
            extrinsics=Extrinsics(world_R_cam=np.eye(3), world_t_cam=np.array([float(index), 0.0, 0.0])),
        ),
    )


def _logged(path: Path) -> dict[str, dict[str, list[object]]]:
    """Every entity of a recording with its components."""
    entities: dict[str, dict[str, list[object]]] = {}
    for chunk in RrdReader(path).stream().to_chunks():
        for name, column in chunk.to_record_batch().to_pydict().items():
            entities.setdefault(str(chunk.entity_path), {})[name.split(":")[-1]] = column[0]
    return entities


def _scene(tmp_path: Path, keep: list[np.ndarray], budget: int, pictures: bool = True) -> tuple[dict[str, dict[str, list[object]]], int]:
    path = tmp_path / "scene.rrd"
    with rr.RecordingStream("test_multiview_scene") as recording:
        recording.save(path)
        log_multiview_scene(Path("world"), [_prediction(index) for index in range(len(keep))], keep, point_budget=budget, pictures=pictures)
    return _logged(path), path.stat().st_size


def test_the_cloud_keeps_to_its_budget_and_has_the_photos_colours(tmp_path: Path) -> None:
    entities, _ = _scene(tmp_path, [np.full((1080, 1920), 255, np.uint8)] * 2, budget=20_000)

    clouds = [entities[f"/world/camera_{index}/points"] for index in range(2)]
    assert 18_000 < sum(len(cloud["positions"]) for cloud in clouds) < 21_000
    assert set(clouds[0]["colors"]) == {(200 << 24) + (30 << 16) + (20 << 8) + 255}
    np.testing.assert_allclose(np.array(clouds[0]["positions"])[:, 2], 2.0)


def test_only_kept_pixels_give_points_and_they_share_the_whole_budget(tmp_path: Path) -> None:
    left_quarter = np.zeros((1080, 1920), np.uint8)
    left_quarter[:, :480] = 255

    entities, _ = _scene(tmp_path, [left_quarter], budget=20_000)

    points = np.array(entities["/world/camera_0/points"]["positions"])
    assert 18_000 < len(points) < 21_000
    assert points[:, 0].max() < -0.6  # (480 - 960) / 1500 * 2


def test_the_pictures_are_no_larger_than_a_screen_shows(tmp_path: Path) -> None:
    entities, size = _scene(tmp_path, [np.full((1080, 1920), 255, np.uint8)], budget=1_000)

    pinhole = entities["/world/camera_0/pinhole"]
    np.testing.assert_allclose(pinhole["resolution"], [[MAX_TEXTURE_SIDE, 576]])  # the photo's plane in 3D fits its camera
    np.testing.assert_allclose(pinhole["image_from_camera"][0][0], 1500.0 * MAX_TEXTURE_SIDE / 1920)
    for picture in ("depth", "filtered_depth", "confidence"):
        image_format = entities[f"/world/camera_0/pinhole/{picture}"]["format"][0]
        assert (image_format["width"], image_format["height"]) == (MAX_DEPTH_SIDE, 360)
    assert size < 1_500_000


def test_without_pictures_only_the_camera_and_its_points_travel(tmp_path: Path) -> None:
    entities, _ = _scene(tmp_path, [np.full((1080, 1920), 255, np.uint8)], budget=1_000, pictures=False)

    assert {name for name in entities if name.startswith("/world")} == {"/world/camera_0", "/world/camera_0/pinhole", "/world/camera_0/points"}


def test_the_points_can_take_a_refined_depth_while_the_picture_keeps_the_predicted_one(tmp_path: Path) -> None:
    path = tmp_path / "scene.rrd"
    with rr.RecordingStream("test_multiview_scene") as recording:
        recording.save(path)
        mask = np.full((1080, 1920), 255, np.uint8)
        refined = np.full((1080, 1920), 3.0, np.float32)
        log_multiview_scene(Path("world"), [_prediction(0)], [mask], point_budget=1_000, pictures=True, depths=[refined])

    entities = _logged(path)
    np.testing.assert_allclose(np.array(entities["/world/camera_0/points"]["positions"])[:, 2], 3.0)
    depth = np.frombuffer(bytes(entities["/world/camera_0/pinhole/depth"]["buffer"][0]), np.float16)
    np.testing.assert_allclose(depth, 2.0)


class FakeCache(MultiviewPredictorCache):
    """A cache that loads nothing."""

    loaded = False

    def holds(self, config: MultiviewPredictorConfig) -> bool:
        return self.loaded

    @contextmanager
    def acquire(self, config: MultiviewPredictorConfig) -> Generator[MultiviewPredictor, None, None]:
        self.loaded = True
        yield object.__new__(MultiviewPredictor)


def test_the_page_says_that_the_model_loads_and_then_that_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_multiview_runtime, "PREDICTOR_CACHE", FakeCache())
    config = MultiviewPredictorConfig(model_name="dmap")

    first, second = ([str(status) for _, status in load_with_status(config, num_photos=3)] for _ in range(2))

    assert first == ["Loading the model: LoopMap + DMap…", "Running LoopMap + DMap on 3 photos…"]
    assert second == ["Running LoopMap + DMap on 3 photos…"]


def test_a_model_that_does_not_load_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_config: MultiviewPredictorConfig) -> MultiviewPredictor:
        raise CheckpointUnavailableError("request access")

    monkeypatch.setattr(_multiview_runtime, "PREDICTOR_CACHE", MultiviewPredictorCache(missing))

    with pytest.raises(gr.Error, match="request access"):
        list(load_with_status(MultiviewPredictorConfig(), num_photos=2))


def test_a_run_of_the_geometry_app_ends_with_the_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    import uuid

    cache = FakeCache()
    predictions = [_prediction(0), _prediction(1)]
    monkeypatch.setattr(_multiview_runtime, "PREDICTOR_CACHE", cache)
    monkeypatch.setattr(multiview_geometry_ui, "PREDICTOR_CACHE", cache)
    monkeypatch.setattr(
        multiview_geometry_ui,
        "run_multiview_geometry",
        lambda **_: MultiviewGeometryResult(predictions, [np.full((1080, 1920), 255, np.uint8)] * 2),
    )
    request = multiview_geometry_ui.MultiviewGeometryRequest(
        rgb_list=[prediction.rgb_image for prediction in predictions],
        predictor_config=MultiviewPredictorConfig(),
        geometry_config=MultiviewGeometryConfig(verbose=True),
    )

    pieces, statuses = zip(*multiview_geometry_ui.multiview_geometry_fn(uuid.uuid4(), request), strict=True)

    assert statuses == ("Loading the model: LoopMap + DMap…", "Running LoopMap + DMap on 2 photos…", "Multiview geometry complete")
    assert isinstance(pieces[-1], bytes) and len(pieces[-1]) < 12_000_000
