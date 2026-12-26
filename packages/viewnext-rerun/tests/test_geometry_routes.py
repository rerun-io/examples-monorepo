"""`/studio/api/lift_multi` with a choice of geometry model: which model runs, and what the studio is told when it cannot."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx2 import Response

from viewnext_rerun.runtime.geometry import GeometryModels, LoadedGeometry, OfferedModel, install_geometry_routes

LABELS: dict[str, str] = {"dmap": "LoopMap + DMap", "loopmap": "LoopMap", "mapanything": "MapAnything"}

PHOTOS: list[tuple[str, tuple[str, bytes]]] = [("images", ("a.jpg", b"a")), ("images", ("b.jpg", b"b"))]


def space() -> SimpleNamespace:
    """The names of the Space's app.py that the routes use."""
    app = FastAPI()
    app.get("/studio/api/health")(lambda: {"ok": True})
    app.post("/studio/api/lift_multi")(lambda: "the Space's own route")
    app.post("/studio/api/lift_posed")(lambda: "the Space's own route")
    return SimpleNamespace(app=app, IMAGE_LIMIT_MB=1, MAX_PHOTOS=8, MAX_POSED=32)


def client(models: GeometryModels) -> TestClient:
    fake = space()
    install_geometry_routes(fake, models)
    return TestClient(fake.app, raise_server_exceptions=False)


def answering(name: str) -> GeometryModels:
    """Both models work and answer with their name, the photos and the size."""

    def run(model: str):
        return lambda images, max_side: f"{model} {b''.join(images).decode()} {max_side}".encode()

    def solve(model: str):
        return lambda images, cameras: f"{model} {b''.join(images).decode()} {cameras}".encode()

    return GeometryModels(default=name, offered={model: OfferedModel(label, LoadedGeometry(run(model), solve(model))) for model, label in LABELS.items()})


def lift(http: TestClient, **form: str) -> Response:
    return http.post("/studio/api/lift_multi", files=PHOTOS, data=form)


@pytest.mark.parametrize("default", ["dmap", "loopmap", "mapanything"])
def test_a_request_without_a_choice_uses_the_servers_default(default: str) -> None:
    assert lift(client(answering(default))).content == f"{default} ab 1024".encode()


@pytest.mark.parametrize("geometry", ["dmap", "loopmap", "mapanything"])
def test_a_request_can_choose_the_model(geometry: str) -> None:
    assert lift(client(answering("loopmap")), geometry=geometry, max_side="512").content == f"{geometry} ab 512".encode()


def test_an_unknown_model_is_refused() -> None:
    response = lift(client(answering("loopmap")), geometry="vggt")
    assert response.status_code == 400
    assert "loopmap" in response.json()["detail"] and "mapanything" in response.json()["detail"]


def failing(error: Exception) -> GeometryModels:
    """LoopMap raises `error`; MapAnything must not be asked instead."""

    def fail(images: list[bytes], _options: object) -> bytes:
        raise error

    def never(images: list[bytes], _options: object) -> bytes:
        raise AssertionError("MapAnything ran although LoopMap was chosen")

    return GeometryModels(default="loopmap", offered={"loopmap": OfferedModel("LoopMap", LoadedGeometry(fail, fail)), "mapanything": OfferedModel("MapAnything", LoadedGeometry(never, never))})


@pytest.mark.parametrize(
    ("error", "status", "words"),
    [
        (ValueError("not a readable image"), 400, ["not a readable image"]),
        (torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 42 MiB"), 500, ["LoopMap", "ran out of GPU memory", "2 photos", "MapAnything"]),
        (MemoryError("LoopMap needs 5.0 GiB of GPU memory but only 1.0 GiB are available"), 500, ["LoopMap", "ran out of GPU memory", "2 photos", "MapAnything"]),
        (RuntimeError("CUDA error: out of memory"), 500, ["LoopMap", "ran out of GPU memory", "2 photos", "MapAnything"]),
        (RuntimeError("LoopMap returned no reconstruction"), 500, ["LoopMap", "returned no reconstruction", "MapAnything"]),
    ],
)
def test_a_failure_is_explained_and_the_other_model_is_not_used(error: Exception, status: int, words: list[str]) -> None:
    response = lift(client(failing(error)))
    assert response.status_code == status
    assert all(word in response.json()["detail"] for word in words), response.json()["detail"]


def test_a_failure_inside_a_model_that_looks_like_bad_input_is_in_the_service_log(capsys: pytest.CaptureFixture[str]) -> None:
    """`LinAlgError` is a `ValueError`: the answer is 400, and only the log can say where it came from."""
    assert lift(client(failing(np.linalg.LinAlgError("Singular matrix")))).status_code == 400
    assert "Traceback" in (log := capsys.readouterr().err) and "Singular matrix" in log


def without_loopmap() -> GeometryModels:
    mapanything = LoadedGeometry(lambda images, max_side: b"points", lambda images, cameras: b"depths")
    offered = {"dmap": "gated too", "loopmap": "gated", "mapanything": mapanything}
    return GeometryModels(default="loopmap", offered={name: OfferedModel(LABELS[name], loaded) for name, loaded in offered.items()})


def test_a_model_that_did_not_load_says_why() -> None:
    http = client(without_loopmap())
    response = lift(http)
    assert response.status_code == 503
    assert "gated" in response.json()["detail"] and "MapAnything" in response.json()["detail"]
    assert lift(http, geometry="mapanything").content == b"points"


def test_health_lists_the_models_for_the_studio() -> None:
    health = client(without_loopmap()).get("/studio/api/health").json()
    assert health["ok"] is True
    assert health["geometry"] == {
        "default": "loopmap",
        "models": [{"id": "dmap", "label": "LoopMap + DMap", "error": "gated too"}, {"id": "loopmap", "label": "LoopMap", "error": "gated"}, {"id": "mapanything", "label": "MapAnything", "error": None}],
    }


def test_the_photo_count_is_checked_before_a_model_runs() -> None:
    http = client(failing(AssertionError("a model ran")))
    response = http.post("/studio/api/lift_multi", files=PHOTOS[:1])
    assert response.status_code == 400 and "2 to 8" in response.json()["detail"]


def test_a_photo_over_the_spaces_size_limit_is_refused() -> None:
    too_large = ("images", ("big.jpg", bytes(1024 * 1024 + 1)))
    assert client(failing(AssertionError("a model ran"))).post("/studio/api/lift_multi", files=[PHOTOS[0], too_large]).status_code == 413


CAMERAS: str = '[{"fov_x": 50}, {"fov_x": 60}]'


def solve(http: TestClient, cameras: str = CAMERAS, **form: str) -> Response:
    return http.post("/studio/api/lift_posed", files=PHOTOS, data={"cameras": cameras, **form})


def test_views_with_known_cameras_follow_the_same_choice() -> None:
    http = client(answering("loopmap"))
    assert solve(http).content == b"loopmap ab [{'fov_x': 50}, {'fov_x': 60}]"
    assert solve(http, geometry="mapanything").content == b"mapanything ab [{'fov_x': 50}, {'fov_x': 60}]"


@pytest.mark.parametrize("cameras", ["no json", '{"fov_x": 50}', "[1, 2]"])
def test_malformed_cameras_are_refused(cameras: str) -> None:
    assert solve(client(failing(AssertionError("a model ran"))), cameras).status_code == 400


def test_a_failed_solve_is_explained_too() -> None:
    response = solve(client(failing(torch.OutOfMemoryError("CUDA out of memory"))))
    assert response.status_code == 500 and "LoopMap ran out of GPU memory on 2 photos" in response.json()["detail"]
