"""Replace ZeroGPU-only routes of app.py with local ones."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.routing import APIRoute

LOCAL_ENCODER: str = "local: Gemma 4 E4B caption + MiniMax-H3 Ref2VA text encoder on this machine (viewnext_rerun.runtime.text_encoder)"
PAGE_SCRIPT: str = """addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector('#segRes button[data-v="480p"]');
  const select = document.getElementById("resolution");
  if (button && select && select.value !== "480p") button.click();
});
"""
PASTE_SCRIPT: str = (Path(__file__).parent / "static" / "paste.js").read_text()


def local_device(gpu_name: str, route: str) -> str:
    return f"{gpu_name}, local (DiT route {route})"


def replace_route(app: FastAPI, path: str, endpoint: Callable[..., Any]) -> None:
    for i, route in enumerate(app.router.routes):
        if isinstance(route, APIRoute) and route.path == path and route.methods is not None and "GET" in route.methods:
            app.router.routes[i] = APIRoute(path, endpoint, methods=["GET"], include_in_schema=False)
            return
    raise KeyError(f"app.py has no GET {path} route any more")


def _route_endpoint(app: FastAPI, path: str) -> Callable[..., Any]:
    for route in app.router.routes:
        if isinstance(route, APIRoute) and route.path == path:
            return route.endpoint
    raise KeyError(f"app.py has no {path} route any more")


def localize(app: FastAPI, device: str) -> None:
    space_health: Callable[[], dict] = _route_endpoint(app, "/studio/api/health")
    replace_route(app, "/studio/api/health", lambda: {**space_health(), "device": device})
    replace_route(app, "/demo/encoder_identity", lambda: dict(here="local (no ZeroGPU token)", encoder=LOCAL_ENCODER))
    replace_route(app, "/static/zerogpu.js", lambda: Response(PAGE_SCRIPT + PASTE_SCRIPT, media_type="text/javascript"))
