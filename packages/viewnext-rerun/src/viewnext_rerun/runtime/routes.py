"""Replace ZeroGPU-only routes of app.py with local ones."""

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.responses import Response
from fastapi.routing import APIRoute

from viewnext_rerun.studio import space_dir

LOCAL_ENCODER: str = "local: Gemma 4 E4B caption + MiniMax-H3 Ref2VA text encoder on this machine (viewnext_rerun.runtime.text_encoder)"
PAGE_SCRIPT: str = """addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector('#segRes button[data-v="480p"]');
  const select = document.getElementById("resolution");
  if (button && select && select.value !== "480p") button.click();
});
"""
STUDIO_SCRIPTS: str = "".join((Path(__file__).parent / "static" / name).read_text() for name in ("paste.js", "geometry.js", "photo_path.js"))


CLOSED_PATH: tuple[tuple[str, str], ...] = (
    (
        '  const curve = new THREE.CatmullRomCurve3(keys.map((k) => k.position), false, "centripetal");\n'
        "  const quats = keys.map((k) => k.quaternion.clone());\n",
        "  const closed = keys.length > 3 && keys[0].position.equals(keys.at(-1).position) && keys[0].quaternion.angleTo(keys.at(-1).quaternion) < 1e-6;\n"
        '  const curve = new THREE.CatmullRomCurve3((closed ? keys.slice(0, -1) : keys).map((k) => k.position), closed, "centripetal");\n'
        "  const quats = [keys.at(closed ? -2 : 0), ...keys, keys.at(closed ? 1 : -1)].map((k) => k.quaternion.clone());\n",
    ),
    ("const q = (i) => quats[Math.max(0, Math.min(quats.length - 1, i))];", "const q = (i) => quats[i + 1];"),
)
"""Edits to the Space's `interpolate()`: a path that ends at its first keyframe goes through the seam like through any other."""


def studio_app(text: str) -> str:
    """The Space's studio/app.js with a smooth seam in closed paths."""
    for old, new in CLOSED_PATH:
        if text.count(old) != 1:
            raise ValueError(f"the studio's app.js no longer has exactly one {old!r}")
        text = text.replace(old, new)
    return text


def local_device(gpu_name: str, route: str) -> str:
    return f"{gpu_name}, local (DiT route {route})"


def replace_route(app: FastAPI, path: str, endpoint: Callable[..., Any], method: Literal["GET", "POST"] = "GET") -> None:
    for i, route in enumerate(app.router.routes):
        if isinstance(route, APIRoute) and route.path == path and route.methods is not None and method in route.methods:
            app.router.routes[i] = APIRoute(path, endpoint, methods=[method], include_in_schema=False)
            return
    raise KeyError(f"app.py has no {method} {path} route any more")


def route_endpoint(app: FastAPI, path: str) -> Callable[..., Any]:
    for route in app.router.routes:
        if isinstance(route, APIRoute) and route.path == path:
            return route.endpoint
    raise KeyError(f"app.py has no {path} route any more")


def localize(app: FastAPI, device: str) -> None:
    space_health: Callable[[], dict] = route_endpoint(app, "/studio/api/health")
    replace_route(app, "/studio/api/health", lambda: {**space_health(), "device": device})
    replace_route(app, "/demo/encoder_identity", lambda: dict(here="local (no ZeroGPU token)", encoder=LOCAL_ENCODER))
    replace_route(app, "/static/zerogpu.js", lambda: Response(PAGE_SCRIPT + STUDIO_SCRIPTS, media_type="text/javascript"))


def smooth_seam_route() -> APIRoute:
    """The studio's app.js with `studio_app`'s edits; it goes before the Space's static files, which have the same path."""
    app_js: str = studio_app((space_dir() / "studio" / "app.js").read_text())
    return APIRoute("/studio/app.js", lambda: Response(app_js, media_type="text/javascript", headers={"cache-control": "no-cache"}))
