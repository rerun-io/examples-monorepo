"""app.py's ZeroGPU-only routes are replaced with local ones, in place, so route order stays the same."""

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.testclient import TestClient

from viewnext_rerun.runtime.routes import local_device, localize, smooth_seam_route


def space_like_app() -> FastAPI:
    app: FastAPI = FastAPI()

    @app.get("/studio/api/health")
    def health() -> dict:
        return dict(ok=True, device="Hugging Face ZeroGPU", models=[], multiview=True)

    @app.get("/demo/encoder_identity")
    def encoder_identity() -> dict:
        raise RuntimeError("ZeroGPU encoder Space is not reachable locally")

    @app.get("/static/zerogpu.js")
    def zerogpu_js() -> Response:
        return Response("badge('ZeroGPU: IP-based quota')", media_type="text/javascript")

    @app.get("/{rest:path}")
    def catch_all(rest: str) -> dict:
        return dict(catch_all=rest)

    return app


def test_health_reports_the_given_device_and_keeps_the_rest() -> None:
    app: FastAPI = space_like_app()
    localize(app, device="NVIDIA GeForce RTX 5090, local (DiT route bf16-fast)")
    body: dict = TestClient(app).get("/studio/api/health").json()
    assert body == dict(ok=True, device="NVIDIA GeForce RTX 5090, local (DiT route bf16-fast)", models=[], multiview=True)


def test_local_device_names_the_gpu_and_the_route() -> None:
    assert local_device("NVIDIA GeForce RTX 5090", "bf16-fast") == "NVIDIA GeForce RTX 5090, local (DiT route bf16-fast)"
    assert local_device("NVIDIA GB10", "bf16-resident") == "NVIDIA GB10, local (DiT route bf16-resident)"


def test_encoder_identity_names_the_local_encoder() -> None:
    app: FastAPI = space_like_app()
    localize(app, device="test GPU")
    response = TestClient(app).get("/demo/encoder_identity")
    assert response.status_code == 200
    assert "Ref2VA" in response.json()["encoder"]


def test_the_page_script_drops_the_zerogpu_badge_and_starts_at_480p() -> None:
    app: FastAPI = space_like_app()
    localize(app, device="test GPU")
    script = TestClient(app).get("/static/zerogpu.js")
    assert script.headers["content-type"].startswith("text/javascript")
    assert "ZeroGPU: IP-based" not in script.text
    assert '#segRes button[data-v="480p"]' in script.text


def test_routes_are_replaced_in_place_before_a_catch_all() -> None:
    app: FastAPI = space_like_app()
    paths: list[str | None] = [getattr(route, "path", None) for route in app.router.routes]
    localize(app, device="test GPU")
    assert [getattr(route, "path", None) for route in app.router.routes] == paths


def test_the_page_script_adds_the_paste_button_and_the_geometry_choice_to_the_studio() -> None:
    app: FastAPI = space_like_app()
    localize(app, device="x")
    script: str = TestClient(app).get("/static/zerogpu.js").text
    assert 'id="emptyPaste"' in script and 'aria-label="Paste image"' in script
    assert "api/lift_multi" in script and "Geometry of several photos" in script
    assert "Path through my photos" in script
    assert "navigator.clipboard.read()" in script and "Paste image from the clipboard" in script
    assert 'querySelector(\'#segRes button[data-v="480p"]\')' in script


def test_the_page_gets_the_interpolator_with_the_smooth_seam_before_the_spaces_own() -> None:
    app: FastAPI = space_like_app()
    app.router.routes[:0] = [smooth_seam_route()]
    script = TestClient(app).get("/studio/app.js")
    assert "const closed = keys.length > 3" in script.text and script.headers["cache-control"] == "no-cache"
