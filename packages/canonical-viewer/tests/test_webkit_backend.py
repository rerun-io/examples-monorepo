"""WebKit gets WebGPU unless it is desktop Safari (patches/re_renderer-0.44.0-webkit-webgpu.patch).

Rerun 0.44 sends every WebKit browser to WebGL, so on iPadOS the gsplat extension falls back to its non-compute renderer
(speckled splats). Playwright's WebKit offers WebGPU and, like desktop Safari, has `window.safari`; without that object
it stands in for iPadOS and iOS Safari. The canonical web viewer must draw splats with the compute kernels there and stay
on WebGL in desktop Safari.

Needs a built canonical web viewer directory (`CANONICAL_WEB_VIEWER_DIR`, from `canonical-viewer-web-build`) and
Playwright's WebKit with a WebGPU adapter (macOS: `playwright install webkit`).
"""

import functools
import http.server
import os
import shutil
import threading
import time
from pathlib import Path

import pytest

sync_api = pytest.importorskip("playwright.sync_api", reason="needs Playwright (playwright-python)")

pytestmark = pytest.mark.integration

SPLATS: Path = Path(__file__).parents[2] / "gsplat-rust-renderer/crates/gsplat-viewer/tests/fixtures/sog_synthetic.rrd"
FALLBACK: str = "Gaussian compute fallback"
"""gsplat-viewer's warning when the device cannot run its compute kernels (WebGL)."""


@pytest.mark.parametrize(("desktop_safari", "compute"), [(False, True), (True, False)], ids=["ipados-webkit", "desktop-safari"])
def test_webkit_draws_splats_with_compute_unless_desktop_safari(desktop_safari: bool, compute: bool, tmp_path: Path) -> None:
    viewer_dir: str | None = os.environ.get("CANONICAL_WEB_VIEWER_DIR")
    if not viewer_dir:
        pytest.skip("needs CANONICAL_WEB_VIEWER_DIR, a canonical web viewer from canonical-viewer-web-build")
    site: Path = tmp_path / "site"
    shutil.copytree(viewer_dir, site / "viewer")
    shutil.copy(SPLATS, site / "splats.rrd")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    origin: str = f"http://127.0.0.1:{server.server_address[1]}"
    messages: list[str] = []
    try:
        with sync_api.sync_playwright() as playwright:
            try:
                browser = playwright.webkit.launch()
            except sync_api.Error as error:
                pytest.skip(f"needs Playwright's WebKit: {error}")
            page = browser.new_page(viewport={"width": 1200, "height": 800})
            page.goto(f"{origin}/")
            if not page.evaluate("async () => !!(navigator.gpu && await navigator.gpu.requestAdapter())"):
                browser.close()
                pytest.skip("this WebKit offers no WebGPU adapter")
            if not desktop_safari:
                page.add_init_script("delete window.safari")
            page.on("console", lambda message: messages.append(message.text))
            page.goto(f"{origin}/viewer/?url={origin}/splats.rrd&analytics=off")
            # The fallback warning comes once the 3D view draws the splats; give the compute path the same time to not warn.
            deadline: float = time.monotonic() + 60.0
            while time.monotonic() < deadline and not any(FALLBACK in message for message in messages):
                page.wait_for_timeout(500)
            safari: str = page.evaluate("typeof window.safari")
            browser.close()
    finally:
        server.shutdown()
    assert (safari == "object") == desktop_safari
    assert any("extension gsplat registered" in message for message in messages), messages[-20:]
    fell_back: bool = any(FALLBACK in message for message in messages)
    assert fell_back != compute, f"{'desktop Safari' if desktop_safari else 'iPadOS WebKit'}: compute fallback {fell_back}; {messages[-20:]}"
