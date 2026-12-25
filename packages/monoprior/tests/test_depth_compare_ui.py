"""The depth-comparison app without weights: each model shows as soon as it is ready, runs replace each other, and stop."""

import re
import threading
import weakref
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from weakref import WeakValueDictionary

import gradio as gr
import numpy as np
import pytest
import rerun as rr
from jaxtyping import Float, Float32, UInt8
from rerun.chunk import RrdReader

from monopriors.gradio_ui import depth_compare_ui as ui
from monopriors.models.metric_depth import BaseMetricPredictor, MetricDepthPrediction, metric_predictor_defaults
from monopriors.models.relative_depth import BaseRelativePredictor, MarigoldV2RelativeConfig, RelativeDepthPrediction, relative_predictor_defaults
from monopriors.models.surface_normal import BaseNormalPredictor, MarigoldV2NormalConfig, SurfaceNormalPrediction, normal_predictor_defaults
from monopriors.rr_logging_utils import SceneExtent, log_depth_map, scene_extent, side_by_side_offset, surface_mask, surface_mesh

RGB: UInt8[np.ndarray, "h w 3"] = np.zeros((8, 12, 3), dtype=np.uint8)
CAMERA: Float32[np.ndarray, "3 3"] = np.array([[10.0, 0.0, 6.0], [0.0, 10.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32)


class Models:
    """What the synthetic predictors do and saw."""

    def __init__(self) -> None:
        self.loads: list[str] = []
        self.calls: list[str] = []
        self.hold: dict[str, threading.Event] = {}
        """A model in here predicts only after its event is set."""
        self.fail: dict[str, Exception] = {}

    def predict(self, name: str) -> None:
        self.calls.append(name)
        if name in self.hold:
            assert self.hold[name].wait(10.0)
        if name in self.fail:
            raise self.fail[name]


class SyntheticRelative(BaseRelativePredictor):
    def __init__(self, name: str, models: Models) -> None:
        self.name, self.models = name, models

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float32[np.ndarray, "3 3"] | None) -> RelativeDepthPrediction:
        assert K_33 is None
        self.models.predict(self.name)
        depth: Float32[np.ndarray, "h w"] = np.full(rgb.shape[:2], 2.0, dtype=np.float32)
        return RelativeDepthPrediction(disparity=1.0 / depth, depth=depth, K_33=CAMERA, confidence=None)


class SyntheticMetric(BaseMetricPredictor):
    def __init__(self, name: str, models: Models) -> None:
        self.name, self.models = name, models

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float[np.ndarray, "3 3"] | None) -> MetricDepthPrediction:
        assert K_33 is None  # an assumed camera would shape UniDepth's depth, which comes back with its own camera
        self.models.predict(self.name)
        ones: Float32[np.ndarray, "h w"] = np.ones(rgb.shape[:2], dtype=np.float32)
        return MetricDepthPrediction(depth_meters=3.5 * ones, confidence=ones, K_33=CAMERA)


class SyntheticNormal(BaseNormalPredictor):
    def __init__(self, name: str, models: Models) -> None:
        self.name, self.models = name, models

    def __call__(self, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float[np.ndarray, "3 3"] | None) -> SurfaceNormalPrediction:
        self.models.predict(self.name)
        normal: Float32[np.ndarray, "h w 3"] = np.zeros(rgb.shape, dtype=np.float32)
        normal[..., 2] = -1.0
        return SurfaceNormalPrediction(normal_hw3=normal, confidence_hw1=np.ones((*rgb.shape[:2], 1), dtype=np.float32))


@pytest.fixture(autouse=True)
def models(monkeypatch: pytest.MonkeyPatch) -> Iterator[Models]:
    """Every registered predictor is synthetic and nothing is loaded yet."""
    state: Models = Models()
    monkeypatch.setattr(ui, "PUMP_SECONDS", 0.02)
    ui._loaded.clear()
    for registry, synthetic in (
        (relative_predictor_defaults, SyntheticRelative),
        (metric_predictor_defaults, SyntheticMetric),
        (normal_predictor_defaults, SyntheticNormal),
    ):
        for config in registry.values():

            def setup(self: object, device: str, synthetic: type = synthetic) -> object:
                name: str = next(key for key, value in ui.PREDICTOR_CONFIGS.items() if value is self)
                state.loads.append(name)
                return synthetic(name, state)

            monkeypatch.setattr(type(config), "setup", setup)
    yield state
    for event in state.hold.values():
        event.set()
    assert ui.SLOT.lock.acquire(timeout=10.0)  # the worker of the test has ended
    ui.SLOT.lock.release()
    ui._loaded.clear()


def start(left: str = "marigold-v2", right: str = "moge-v2", normals: bool = False) -> Generator[ui.RunYield, None, None]:
    return ui.run_app(RGB, left, right, normals, True, 0.04)


def entities(pieces: list[bytes | dict[str, object]], tmp_path: Path) -> set[str]:
    """Entities with data in the pieces a run yielded, each read on its own as the viewer does; a clear is not data."""
    path: Path = tmp_path / "piece.rrd"
    found: set[str] = set()
    for piece in pieces:
        if not isinstance(piece, bytes):
            continue
        path.write_bytes(piece)
        reader: RrdReader = RrdReader(path)
        for recording in reader.recordings():
            for chunk in reader.stream(store=recording).to_chunks():
                if not any("Clear" in column.name for column in chunk.to_record_batch().schema):
                    found.add(str(chunk.entity_path))
    return found


def test_the_quick_model_shows_while_the_slow_one_still_runs(models: Models, tmp_path: Path) -> None:
    models.hold["marigold-v2"] = threading.Event()
    run: Generator[ui.RunYield, None, None] = start()
    received: list[bytes | dict[str, object]] = []
    for data, status, _ in run:
        received.append(data)
        if "**MoGe V2**" in str(status) and "Marigold V2 is running" in str(status):
            break
    shown: set[str] = entities(received, tmp_path)
    assert {"/right/surface", "/right/points", "/right/camera/pinhole/depth"} <= shown
    assert "/left/surface" not in shown
    models.hold["marigold-v2"].set()
    steps: list[ui.RunYield] = list(run)
    assert "/left/surface" in entities([step[0] for step in steps], tmp_path)
    assert str(steps[-1][1]).startswith("Done")


def test_normals_come_after_both_depth_maps(models: Models, tmp_path: Path) -> None:
    received: list[bytes | dict[str, object]] = [step[0] for step in start(normals=True)]
    assert models.calls == ["moge-v2", "marigold-v2", "moge-v2-normal", "marigold-v2-normal"]
    assert {"/left/camera/pinhole/normals", "/right/camera/pinhole/normals"} <= entities(received, tmp_path)


def test_a_second_photo_does_not_load_the_models_again(models: Models) -> None:
    list(start())
    list(start())
    assert models.loads == ["moge-v2", "marigold-v2"]
    list(start(left="zipdepth"))
    assert models.loads == ["moge-v2", "marigold-v2", "zipdepth"]
    assert set(ui._loaded) == {"zipdepth", "moge-v2"}


class Backbone:
    """Stands for a Marigold V2 backbone: 20 GiB or more, shared by the predictors of one backend."""


@dataclass
class Backbones:
    """Which backbones are alive, and which were ever loaded."""

    alive: WeakValueDictionary[str, Backbone] = field(default_factory=WeakValueDictionary)
    loads: list[str] = field(default_factory=list)

    def take(self, backend: str) -> Backbone:
        backbone: Backbone | None = self.alive.get(backend)
        if backbone is None:
            assert not self.alive, f"{backend} loads while {list(self.alive)} is on the GPU"
            backbone = Backbone()
            self.alive[backend] = backbone
            self.loads.append(backend)
        return backbone


@pytest.fixture
def backbones(models: Models, monkeypatch: pytest.MonkeyPatch) -> Backbones:
    """Marigold's predictors share a backbone per backend, and only one fits on the GPU."""
    state: Backbones = Backbones()

    def setup_with(synthetic: type) -> Callable[..., object]:
        def setup(self: MarigoldV2RelativeConfig | MarigoldV2NormalConfig, device: str) -> object:
            kind: str = getattr(self, "output", "normals")
            predictor = synthetic(f"{self.backend} {kind}", models)
            predictor.backbone = state.take(self.backend)
            return predictor

        return setup

    monkeypatch.setattr(MarigoldV2RelativeConfig, "setup", setup_with(SyntheticRelative))
    monkeypatch.setattr(MarigoldV2NormalConfig, "setup", setup_with(SyntheticNormal))
    return state


def test_a_change_between_marigold_outputs_keeps_their_shared_backbone(backbones: Backbones) -> None:
    list(start(left="marigold-v2"))
    list(start(left="marigold-v2-see-through"))
    list(start(left="marigold-v2", normals=True))
    assert backbones.loads == ["tensorrt"]
    list(start(left="zipdepth"))
    assert not backbones.alive  # and it still goes when no model needs it


def test_a_change_of_the_backend_frees_the_old_one_first(backbones: Backbones) -> None:
    list(start(left="marigold-v2", normals=True))
    steps: list[ui.RunYield] = list(start(left="marigold-v2-torch", normals=True))
    assert backbones.loads == ["tensorrt", "torch"]
    assert list(backbones.alive) == ["torch"]
    assert str(steps[-1][1]).startswith("Done")


def test_the_two_backends_against_each_other_swap_once_per_run(backbones: Backbones, models: Models, tmp_path: Path) -> None:
    steps: list[ui.RunYield] = list(start(left="marigold-v2", right="marigold-v2-torch", normals=True))
    assert models.calls == ["tensorrt depth", "tensorrt normals", "torch depth", "torch normals"]
    assert {"/left/surface", "/right/surface", "/left/camera/pinhole/normals", "/right/camera/pinhole/normals"} <= entities([s[0] for s in steps], tmp_path)
    assert str(steps[-1][1]).startswith("Done")
    models.calls.clear()
    list(start(left="marigold-v2", right="marigold-v2-torch", normals=True))
    assert models.calls == ["torch depth", "torch normals", "tensorrt depth", "tensorrt normals"]  # what is loaded goes first
    assert backbones.loads == ["tensorrt", "torch", "tensorrt"]


def test_the_backend_that_ran_stands_beside_the_time(backbones: Backbones) -> None:
    last: str = str(list(start(left="marigold-v2", right="marigold-v2-torch", normals=True))[-1][1])
    assert re.search(r"\*\*Marigold V2\*\* [\d.]+ s, TensorRT FP8", last)
    assert re.search(r"\*\*Marigold V2 \(PyTorch\)\*\* [\d.]+ s, PyTorch FP8, first run after loading", last)
    assert "take turns" in last
    assert "normals" not in last  # their times stand in the table: the status has room for a few words
    again: str = str(list(start(left="marigold-v2-torch"))[-1][1])
    assert "first run" not in again.split("**Marigold V2 (PyTorch)**")[1]


def test_a_backend_that_cannot_run_here_says_why_beside_the_other_model(models: Models, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def setup(self: object, device: str) -> object:
        raise RuntimeError("no engine for this GPU; choose backend='torch'")

    monkeypatch.setattr(MarigoldV2RelativeConfig, "setup", setup)
    steps: list[ui.RunYield] = list(start(normals=True))
    assert "choose backend='torch'" in str(steps[-1][1])
    assert "/right/surface" in entities([step[0] for step in steps], tmp_path)


def test_the_first_run_after_the_start_up_load_loads_nothing(models: Models) -> None:
    ui.load_default_models()
    loaded: list[str] = list(models.loads)
    assert set(loaded) == {"marigold-v2", "moge-v2", "marigold-v2-normal", "moge-v2-normal"}
    list(start(normals=True))
    assert models.loads == loaded


def test_stop_ends_the_run_after_the_prediction_that_is_running(models: Models) -> None:
    models.hold["moge-v2"] = threading.Event()
    run: Generator[ui.RunYield, None, None] = start()
    while not models.calls:
        next(run)
    ui.request_stop()
    models.hold["moge-v2"].set()
    assert str(list(run)[-1][1]).startswith("Stopped")
    assert models.calls == ["moge-v2"]


def test_a_closed_page_stops_its_run_and_frees_the_slot(models: Models) -> None:
    models.hold["moge-v2"] = threading.Event()
    run: Generator[ui.RunYield, None, None] = start()
    while not models.calls:
        next(run)
    run.close()
    models.hold["moge-v2"].set()
    assert ui.SLOT.lock.acquire(timeout=10.0)
    ui.SLOT.lock.release()
    assert models.calls == ["moge-v2"]


def test_one_model_without_an_answer_does_not_hide_the_other(models: Models, tmp_path: Path) -> None:
    models.fail["marigold-v2"] = ValueError("only sky")
    steps: list[ui.RunYield] = list(start(normals=True))
    assert "/right/surface" in entities([step[0] for step in steps], tmp_path)
    assert "only sky" in "".join(str(step[2]) for step in steps)
    assert "marigold-v2-normal" not in models.calls


def logged(pieces: list[bytes | dict[str, object]], tmp_path: Path) -> list[tuple[str, dict[str, object]]]:
    """Every entity and its first row's values, in the order a run logged them."""
    path: Path = tmp_path / "piece.rrd"
    rows: list[tuple[str, dict[str, object]]] = []
    for piece in pieces:
        if isinstance(piece, bytes):
            path.write_bytes(piece)
            reader: RrdReader = RrdReader(path)
            for recording in reader.recordings():
                for chunk in reader.stream(store=recording).to_chunks():
                    rows.append((str(chunk.entity_path), chunk.to_record_batch().slice(0, 1).to_pylist()[0]))
    return rows


def test_the_photo_shows_from_the_start_and_a_failed_model_has_no_camera(models: Models, tmp_path: Path) -> None:
    models.hold["moge-v2"] = threading.Event()
    models.fail["marigold-v2"] = ValueError("only sky")
    run: Generator[ui.RunYield, None, None] = start()
    pieces: list[bytes | dict[str, object]] = []
    while "/photo" not in entities(pieces, tmp_path):
        pieces.append(next(run)[0])
    assert models.calls in ([], ["moge-v2"])  # nothing is predicted yet
    models.hold["moge-v2"].set()
    pieces += [step[0] for step in run]
    camera_size: dict[str, object] = {
        entity: row["Pinhole:image_plane_distance"] for entity, row in logged(pieces, tmp_path) if "Pinhole:image_plane_distance" in row
    }  # the last one counts
    assert camera_size["/left/camera/pinhole"] == [0.0]
    assert camera_size["/right/camera/pinhole"] == [pytest.approx(0.1)]


def test_no_picture_is_a_jpeg(tmp_path: Path) -> None:
    """The viewer still draws a cleared JPEG, and fails when the next one has another size."""
    rows: list[tuple[str, dict[str, object]]] = logged([step[0] for step in start(normals=True)], tmp_path)
    assert {"/photo", "/left/camera/pinhole/normals"} <= {entity for entity, _ in rows}
    assert not [entity for entity, row in rows if any("EncodedImage" in name for name in row)]


def test_a_page_hears_nothing_while_nothing_changes(models: Models) -> None:
    models.hold["moge-v2"] = threading.Event()
    threading.Timer(1.0, models.hold["moge-v2"].set).start()
    assert len(list(start())) < 20  # 50 pumps in the second that the model takes


def test_a_result_that_comes_after_stop_is_not_logged(models: Models, tmp_path: Path) -> None:
    models.hold["moge-v2"] = threading.Event()
    run: Generator[ui.RunYield, None, None] = start()
    pieces: list[bytes | dict[str, object]] = []
    while not models.calls:
        pieces.append(next(run)[0])
    ui.request_stop()
    models.hold["moge-v2"].set()
    pieces += [step[0] for step in run]
    assert "/right/surface" not in entities(pieces, tmp_path)


def test_a_held_error_keeps_no_tensor_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tensor:
        """Stands for memory on the GPU that a failed prediction still names."""

    held: list[weakref.ref[Tensor]] = []

    def fail(self: SyntheticRelative, rgb: UInt8[np.ndarray, "h w 3"], K_33: Float32[np.ndarray, "3 3"] | None) -> RelativeDepthPrediction:
        tensor: Tensor = Tensor()
        held.append(weakref.ref(tensor))
        raise RuntimeError("out of memory")

    monkeypatch.setattr(SyntheticRelative, "__call__", fail)
    with pytest.raises(gr.Error, match="out of memory") as caught:
        list(start())
    assert caught.value.__cause__ is not None and held[0]() is None


def test_a_failed_run_says_why_and_the_next_one_works(models: Models) -> None:
    models.fail["moge-v2"] = RuntimeError("out of memory")
    with pytest.raises(gr.Error, match="out of memory"):
        list(start())
    models.fail.clear()
    assert str(list(start())[-1][1]).startswith("Done")


def test_a_photo_and_two_different_models_are_needed() -> None:
    assert [step[1] for step in ui.run_app(None, "marigold-v2", "moge-v2", True, True, 0.04)] == ["Choose a photo first."]
    assert [step[1] for step in start(left="moge-v2")] == ["Choose two different models."]


def test_every_depth_model_is_on_offer() -> None:
    assert set(ui.MODEL_NAMES) == {*relative_predictor_defaults, *metric_predictor_defaults, "marigold-v2-torch"}


@pytest.mark.parametrize("name", [name for name in ui.MODEL_NAMES if name != "moge-v2"])
def test_every_depth_model_runs_and_a_metric_one_tells_its_distance(name: str) -> None:
    steps: list[ui.RunYield] = list(start(left=name))
    assert str(steps[-1][1]).startswith("Done")
    assert ("3.50 m" in "".join(str(step[2]) for step in steps)) == (name in metric_predictor_defaults)


def test_a_large_photo_is_reduced(models: Models) -> None:
    steps = list(ui.run_app(np.zeros((1000, 3072, 3), dtype=np.uint8), "marigold-v2", "moge-v2", False, True, 0.04))
    assert "1536 x 500" in "".join(str(step[2]) for step in steps)


def test_the_page_builds() -> None:
    assert isinstance(ui.build_demo(examples=[]), gr.Blocks)


def test_two_scenes_with_different_units_stand_side_by_side() -> None:
    """A wide photo whose second model has another unit: 60 px / 20 px = 3 median depths wide each, and a gap."""
    depth: Float32[np.ndarray, "h w"] = np.full((20, 60), 2.0, dtype=np.float32)
    K_33: Float32[np.ndarray, "3 3"] = np.array([[20.0, 0.0, 30.0], [0.0, 20.0, 10.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    first: SceneExtent = scene_extent(depth, K_33)
    second: SceneExtent = scene_extent(5.0 * depth, K_33)
    assert (first.median, second.median) == (2.0, 10.0)
    assert 2.8 < side_by_side_offset(first, second) < 3.2
    assert first.height == pytest.approx(1.0)


def test_the_surface_is_cut_at_a_depth_step_and_where_there_is_no_depth() -> None:
    depth: Float32[np.ndarray, "h w"] = np.full((20, 40), 1.0, dtype=np.float32)
    depth[:, 20:] = 3.0
    depth[:4] = np.inf
    rgb: UInt8[np.ndarray, "h w 3"] = np.zeros((20, 40, 3), dtype=np.uint8)

    def spans_the_step(threshold: float | None) -> bool:
        mesh = surface_mesh(depth, CAMERA, rgb, surface_mask(depth, threshold), across_gaps=threshold is None)
        assert mesh is not None and mesh.vertex_positions is not None and mesh.triangle_indices is not None
        positions = np.asarray(mesh.vertex_positions.as_arrow_array().to_pylist(), dtype=np.float32)
        triangles = np.asarray(mesh.triangle_indices.as_arrow_array().to_pylist(), dtype=np.int64)
        assert np.isfinite(positions).all()
        z = positions[triangles][..., 2]
        return bool((z.max(axis=1) - z.min(axis=1) > 1.0).any())

    assert spans_the_step(None)
    assert not spans_the_step(0.04)


def test_a_photo_without_any_depth_has_no_surface() -> None:
    assert surface_mesh(np.full((8, 12), np.inf, dtype=np.float32), CAMERA, RGB, np.zeros((8, 12), dtype=bool)) is None


def test_depths_too_large_for_half_precision_do_not_set_the_colours(monkeypatch: pytest.MonkeyPatch) -> None:
    pictures: list[rr.DepthImage] = []
    monkeypatch.setattr(rr, "log", lambda path, picture, static: pictures.append(picture))
    depth: Float32[np.ndarray, "h w"] = np.linspace(1.0, 3.0, 96, dtype=np.float32).reshape(8, 12)
    depth[0] = 1e6
    log_depth_map(Path("depth"), depth, half_precision=True)
    assert pictures[0].depth_range is not None
    assert pictures[0].depth_range.as_arrow_array().to_pylist()[0][1] < 3.1
