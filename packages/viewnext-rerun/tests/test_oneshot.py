"""The one-shot batch job, up to the point where it needs the models."""

import json
from pathlib import Path

import pytest
from serde.json import to_json

from viewnext_rerun.apis.oneshot import Config, main
from viewnext_rerun.client import read_request, save_request
from viewnext_rerun.records import JobStatus, RenderSummary
from viewnext_rerun.studio import StudioRequest, studio_request

EYE: list[float] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def saved_request(folder: Path) -> StudioRequest:
    """A two-photo studio scene, saved as every render saves its input."""
    views = [
        {"name": name, "c2w": EYE, "header": {"K": [[320.0, 0.0, 32.0], [0.0, 320.0, 32.0], [0.0, 0.0, 1.0]], "width": 64, "height": 64}, "dataURL": f"data:image/jpeg;base64,{blob}"}
        for name, blob in (("a", "AAAA"), ("b", "////"))
    ]
    key = {"position": [0.0, 0.0, 0.0], "quaternion": [0.0, 0.0, 0.0, 1.0], "fov": 60.0}
    request: StudioRequest = studio_request({"settings": {"aspect": "9:16"}, "views": views, "keys": [key] * 6}, mode="image")
    save_request(folder, request)
    return request


def summary(status: JobStatus, prompt: str) -> str:
    return to_json(RenderSummary("x", "photos", "image", "480p", "1", status, wall_s=1.0, prompt=prompt, error=None, timings=None))


@pytest.fixture
def no_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("VIEWNEXT_MODELS", str(tmp_path / "no-models"))
    monkeypatch.setenv("VIEWNEXT_DATA", str(tmp_path / "data"))
    return tmp_path


def test_a_saved_request_reads_back_as_it_was(tmp_path: Path) -> None:
    request: StudioRequest = saved_request(tmp_path / "scene")
    assert read_request(tmp_path / "scene") == request
    assert request.aspect_ratio == "9:16"


def test_finished_folders_are_left_alone_and_load_no_model(no_models: Path) -> None:
    saved_request(no_models / "scene")
    (no_models / "scene" / "summary.json").write_text(summary("COMPLETED", "a hall"))
    main(Config(requests=(no_models / "scene",), prompt="a hall"))
    assert not (no_models / "data").exists()


@pytest.mark.parametrize(("status", "prompt"), [("FAILED", "a hall"), ("COMPLETED", "a garden")])
def test_a_failed_or_different_render_is_done_again(no_models: Path, status: JobStatus, prompt: str) -> None:
    saved_request(no_models / "scene")
    (no_models / "scene" / "summary.json").write_text(summary(status, prompt))
    with pytest.raises(FileNotFoundError, match="no-models"):
        main(Config(requests=(no_models / "scene",), prompt="a hall"))


def test_a_folder_with_a_missing_photo_stops_the_job_before_a_model_loads(no_models: Path) -> None:
    saved_request(no_models / "scene")
    (no_models / "scene" / "input-01.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="input-01.jpg"):
        main(Config(requests=(no_models / "scene",), prompt="a hall"))


def test_a_path_shape_that_the_studio_does_not_have_is_refused(tmp_path: Path) -> None:
    saved_request(tmp_path / "scene")
    cameras = json.loads((tmp_path / "scene" / "cameras.json").read_text())
    cameras["targets"]["path"]["width"] = 900
    (tmp_path / "scene" / "cameras.json").write_text(json.dumps(cameras))
    with pytest.raises(ValueError, match="900x1280"):
        read_request(tmp_path / "scene")
