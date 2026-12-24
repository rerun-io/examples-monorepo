"""The Gradio app without a GPU: it builds, maps its settings onto the CLI's config, saves each run, waits for the GPU
lock only around a run, and reports stopped and failed runs."""

import fcntl
import os
import time
import weakref
from collections.abc import Generator, Iterator
from pathlib import Path

import gradio as gr
import pytest
import rerun as rr
from gradio_rerun import Rerun
from rerun.chunk import RrdReader

from vistadream.api.single_img_pipeline import CheckStop, Progress, SceneConfig, SceneResult
from vistadream.gradio_ui import app


class Model:
    """Stands for a model that must leave the GPU with the run that loaded it."""

    def predict(self) -> None:
        raise KeyError("depth")


class QuickPipeline:
    """A run that logs one point through the current recording; ``hold`` keeps it running until it is stopped."""

    hold: bool = False
    fail: bool = False
    seen: list[SceneConfig] = []
    models: list[weakref.ref[Model]] = []

    def __init__(self, config: SceneConfig, on_progress: Progress, check_stop: CheckStop) -> None:
        self.config: SceneConfig = config
        self.check_stop: CheckStop = check_stop
        self.on_progress: Progress = on_progress
        self.seen.append(config)

    def __call__(self) -> SceneResult:
        self.on_progress("Predicting depth")
        time.sleep(0.05)
        rr.log("world/point", rr.Points3D([[0.0, 0.0, 0.0]]))
        if self.fail:
            model: Model = Model()
            self.models.append(weakref.ref(model))
            try:
                model.predict()
            except KeyError as error:
                raise ValueError("no depth here") from error
        while self.hold:
            self.check_stop()
            time.sleep(0.01)
        ply: Path = self.config.output_dir / "scene.ply"
        ply.write_bytes(b"ply")
        sog: Path = ply.with_suffix(".sog")
        sog.write_bytes(b"sog")
        return SceneResult(ply=ply, sog=sog, num_splats=1234, num_filled=2, seconds={"depth": 0.1})


@pytest.fixture
def photo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setattr(app, "SingleImagePipeline", QuickPipeline)
    monkeypatch.setattr(app, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(app, "PUMP_SECONDS", 0.02)
    monkeypatch.setattr(app.SLOT, "gpu_lock", None)
    monkeypatch.setattr(QuickPipeline, "seen", [])
    yield tmp_path / "photo.jpg"


def start(photo: Path) -> Generator[app.RunYield, None, None]:
    return app.run_app(str(photo), "coarse", 40, 6, 512, 12, 20.0)


def status(step: app.RunYield) -> str:
    assert isinstance(step[1], str)
    return step[1]


def test_the_app_has_one_photo_input_and_one_streaming_viewer() -> None:
    blocks: list[object] = list(app.build(examples=[]).blocks.values())
    viewers: list[Rerun] = [block for block in blocks if isinstance(block, Rerun)]
    assert len(viewers) == 1 and viewers[0].streaming
    assert len([block for block in blocks if isinstance(block, gr.Image)]) == 1


def test_run_without_a_photo_asks_for_one() -> None:
    (step,) = list(app.run_app(None, "coarse", 30, 10, 512, 25, 30.0))
    assert status(step) == "Choose a photo first."


def test_a_run_uses_the_clis_config_and_offers_the_recording_and_the_splats(photo: Path) -> None:
    steps: list[app.RunYield] = list(start(photo))
    (config,) = QuickPipeline.seen
    assert (config.image_path, config.stage, config.n_frames, config.max_resolution) == (photo, "coarse", 6, 512)
    assert (config.expansion_percent, config.flux.num_steps, config.flux.guidance) == (0.4, 12, 20.0)

    *_, done, play = steps
    assert any(isinstance(step[0], bytes) and step[0] for step in steps)
    assert status(done).startswith("Done in")
    assert "1,234" in str(done[2])
    assert isinstance(play[0], dict)  # after the finished layout: play the flight from its start
    command = play[0]["_command"]
    assert isinstance(command, dict)
    assert (command["timeline"], command["time"], command["play"]) == ("flight", "0", True)
    files = done[4]
    assert isinstance(files, dict) and isinstance(files["value"], list)
    saved, *splats = (Path(path) for path in files["value"])
    assert "/world/point" in {str(chunk.entity_path) for chunk in RrdReader(saved).stream().to_chunks()}
    assert [path.name for path in splats] == ["scene.sog", "scene.ply"]


def test_stop_ends_the_run_and_frees_the_slot(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QuickPipeline, "hold", True)
    run = start(photo)
    next(run)
    app.request_stop()
    said: list[str] = [status(step) for step in run]  # the run alone writes the status: a second writer would race it
    assert said[-1].startswith("Stopped after") and set(said[:-1]) <= {"Stopping…"}
    assert app.SLOT.lock.acquire(blocking=False)
    app.SLOT.lock.release()


def test_stop_also_ends_the_wait_for_the_previous_run(photo: Path) -> None:
    app.SLOT.lock.acquire()  # a run whose page was closed, still ending
    run = start(photo)
    assert status(next(run)).startswith("Waiting for the previous run")
    app.request_stop()
    assert status(next(run)) == "Stopped."
    app.SLOT.lock.release()
    assert list(run) == [] and QuickPipeline.seen == []


def test_a_failed_run_raises_its_error_and_frees_the_slot(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QuickPipeline, "fail", True)
    with pytest.raises(gr.Error, match="no depth here") as _held:
        list(start(photo))
    assert QuickPipeline.models[-1]() is None  # the error is still held here, and must not hold its frames' models
    assert app.SLOT.lock.acquire(blocking=False)
    app.SLOT.lock.release()


def test_the_gpu_lock_is_held_around_a_run_only(photo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock: Path = tmp_path / "gpu.lock"
    monkeypatch.setattr(app.SLOT, "gpu_lock", lock)
    other: int = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(other, fcntl.LOCK_EX)
    run = start(photo)
    assert status(next(run)).startswith("Waiting for the GPU")
    os.close(other)
    assert any(isinstance(step[1], str) and step[1].startswith("Done") for step in run)
    mine: int = os.open(lock, os.O_RDWR)
    fcntl.flock(mine, fcntl.LOCK_EX | fcntl.LOCK_NB)  # free again
    os.close(mine)


def test_a_closed_page_leaves_a_complete_recording(photo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(QuickPipeline, "hold", True)
    run = start(photo)
    next(run)
    run.close()  # what Gradio does when the page goes
    assert app.SLOT.lock.acquire(timeout=5.0)  # the worker has ended
    app.SLOT.lock.release()
    (saved,) = app.RUNS_DIR.glob("*/*.rrd")
    assert "/world/point" in str(RrdReader(saved).store().schema())  # only a complete file has the index this reads


def test_stop_also_ends_the_wait_for_the_gpu(photo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock: Path = tmp_path / "gpu.lock"
    monkeypatch.setattr(app.SLOT, "gpu_lock", lock)
    other: int = os.open(lock, os.O_RDWR | os.O_CREAT)
    fcntl.flock(other, fcntl.LOCK_EX)
    run = start(photo)
    next(run)
    app.request_stop()
    assert status(list(run)[-1]) == "Stopped."
    assert QuickPipeline.seen == [] and app.SLOT.lock.acquire(blocking=False)
    app.SLOT.lock.release()
    os.close(other)
