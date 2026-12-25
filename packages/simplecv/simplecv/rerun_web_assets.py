"""Serve the web viewer of ``gradio_rerun`` as a small script and a cached WASM file.

``gradio_rerun`` ships its viewer as one JavaScript file with the WASM inside as base64 text (214 MB for a 160 MB
viewer). A browser reads, parses and decodes that text on every visit, cached or not, and it cannot keep the compiled
code, because a ``data:`` URL has no cache entry. Measured on an M4 Mac over a home network: 5.9 s until the viewer is
ready on a first visit and 3.6 to 5.3 s on later ones; with a WASM file, 0.5 s and 0.4 s.

:class:`RerunWebAssets` answers those requests before Gradio does: the script without the text, and the WASM at a URL
that names its hash, compressed once and cached for good. An app adds it with
``demo.launch(app_kwargs=rerun_web_assets_kwargs())``.

Not for an environment without Gradio, which brings starlette and brotli. The right home for this is gradio-rerun's own build: drop this module once ``recipes/gradio-rerun-src`` emits a file.
"""

import base64
import hashlib
import importlib.util
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import brotli
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

WASM_NAME: str = "re_viewer_bg.wasm"
"""File name of the viewer's WASM, beside the component's ``index.js``."""
COMPONENT_FILE: re.Pattern[str] = re.compile(r"/custom_component/[^/]+/client/component/(index\.js|re_viewer_bg\.wasm)$")
INLINE_WASM: re.Pattern[bytes] = re.compile(rb"data:application/wasm;base64,([A-Za-z0-9+/=]+)")
COMPILE_CALL: bytes = b"WebAssembly.compileStreaming("


@dataclass(frozen=True, slots=True)
class SplitViewer:
    """The viewer's script without its WASM, and the WASM."""

    script: bytes
    """``index.js`` that compiles :data:`WASM_NAME`, a file beside it."""
    wasm: bytes
    """The WASM that the script held."""


def split_viewer(bundle: bytes) -> SplitViewer | None:
    """Take the WASM out of ``gradio_rerun``'s script; None when the script does not hold and compile exactly one."""
    found: list[re.Match[bytes]] = list(INLINE_WASM.finditer(bundle))
    if len(found) != 1 or bundle.count(COMPILE_CALL) != 1:
        return None
    wasm: bytes = base64.b64decode(found[0].group(1))
    version: str = hashlib.sha256(wasm).hexdigest()[:16]
    # The stock call compiles a Response that the script built itself, for its progress text, and a browser keeps compiled
    # code only for a Response from the network. So the new call ignores its argument, which now loads an empty data URL.
    compile_call: bytes = f'((_) => WebAssembly.compileStreaming(fetch(new URL("./{WASM_NAME}?v={version}", import.meta.url))))('.encode()
    script: bytes = bundle[: found[0].start(1)] + bundle[found[0].end(1) :]
    return SplitViewer(script=script.replace(COMPILE_CALL, compile_call), wasm=wasm)


class RerunWebAssets:
    """ASGI middleware that answers the requests for the viewer's script and WASM; every other one goes to ``app``."""

    def __init__(self, app: ASGIApp, split: SplitViewer) -> None:
        self.app: ASGIApp = app
        self.split: SplitViewer = split
        self.wasm_brotli: bytes = brotli.compress(split.wasm, quality=5, lgwin=24)
        """Quality 5 takes 2 s for the 160 MB viewer and gives 26 MB; quality 9 takes 15 s for 24 MB."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        wanted: re.Match[str] | None = COMPONENT_FILE.search(scope["path"]) if scope["type"] == "http" else None
        if wanted is None:
            await self.app(scope, receive, send)
            return
        response: Response
        if wanted.group(1) != WASM_NAME:
            response = Response(self.split.script, media_type="application/javascript", headers={"Cache-Control": "no-cache"})
        else:
            headers: dict[str, str] = {"Cache-Control": "public, max-age=31536000, immutable", "Vary": "Accept-Encoding"}
            compressed: bool = "br" in Headers(scope=scope).get("accept-encoding", "")
            if compressed:
                headers["Content-Encoding"] = "br"
            response = Response(self.wasm_brotli if compressed else self.split.wasm, media_type="application/wasm", headers=headers)
        await response(scope, receive, send)


def rerun_web_assets_kwargs() -> dict[str, Any]:
    """``app_kwargs`` for ``Blocks.launch``; empty, with a line on the terminal, when the installed viewer has another shape."""
    spec = importlib.util.find_spec("gradio_rerun")
    if spec is None or spec.origin is None:
        raise ModuleNotFoundError("gradio_rerun is not installed")
    split: SplitViewer | None = split_viewer((Path(spec.origin).parent / "templates" / "component" / "index.js").read_bytes())
    if split is None:
        print("gradio_rerun's script holds no inline WASM: it is served as it is.")
        return {}
    return {"middleware": [Middleware(RerunWebAssets, split=split)]}
