"""rerun-canonical opens a catalog segment and draws extension data from it (the catalog lane of the canonical viewer).

A loopback stock `rerun server` serves the gsplat SOG fixture as a one-segment dataset: two SOG layers (`/v2`, `/v3`)
that only the gsplat extension decodes, and their decoded splats (`/expected`), which stock Rerun draws too. The canonical
viewer must decode both SOG layers from the catalog and draw more than twice the stock viewer's splat pixels.
"""

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from jaxtyping import UInt8
from PIL import Image

pytestmark = pytest.mark.integration

FIXTURE: Path = Path(__file__).parents[2] / "gsplat-rust-renderer/crates/gsplat-viewer/tests/fixtures/sog_synthetic.rrd"


def segment_url(catalog: str) -> str:
    """The URL of the one segment of the server's `canonical` dataset, once the server answers.

    `rerun.catalog.CatalogClient` needs datafusion, which this environment does not carry; its binding lists datasets
    and builds segment URLs without it.
    """
    import rerun_bindings

    deadline: float = time.monotonic() + 30.0
    while True:
        try:
            datasets = rerun_bindings.CatalogClientInternal(catalog).datasets(include_hidden=False)
            break
        except ConnectionError as error:  # the server is still starting
            if time.monotonic() > deadline:
                raise RuntimeError(f"{catalog} did not answer") from error
            time.sleep(0.2)
    dataset = next(dataset for dataset in datasets if dataset.entry_details().name == "canonical")
    (segment,) = dataset.segment_ids()
    return dataset.segment_url(segment)


def settled_window(viewer, path: Path, timeout_s: float = 60.0) -> UInt8[np.ndarray, "h w 3"]:
    """The whole window once two screenshots in a row are equal and not blank."""
    deadline: float = time.monotonic() + timeout_s
    previous: UInt8[np.ndarray, "h w 3"] | None = None
    while time.monotonic() < deadline:
        viewer.save_screenshot(str(path))
        with Image.open(path) as screenshot:
            pixels: UInt8[np.ndarray, "h w 3"] = np.asarray(screenshot.convert("RGB"), dtype=np.uint8)
        if int(pixels.max()) - int(pixels.min()) > 20 and previous is not None and np.array_equal(previous, pixels):
            return pixels
        previous = pixels
        time.sleep(0.5)
    raise RuntimeError(f"Viewer pixels did not settle: {path}")


def test_canonical_viewer_draws_splats_from_a_catalog_segment(canonical_viewer: Path, tmp_path: Path) -> None:
    from canonical_viewer.pixels import STOCK_VIEWER, free_port, spawn_viewer

    data: Path = tmp_path / "dataset"
    data.mkdir()
    shutil.copy(FIXTURE, data / FIXTURE.name)
    port: int = free_port()
    server = subprocess.Popen([str(STOCK_VIEWER), "server", "--port", str(port), "-d", f"canonical={data}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # fmt: skip
    saturated: dict[str, float] = {}
    sog_decodes: list[str] = []
    try:
        url: str = segment_url(f"rerun+http://127.0.0.1:{port}")
        for name, binary in (("canonical", canonical_viewer), ("stock", STOCK_VIEWER)):
            with spawn_viewer(binary) as viewer:
                viewer.open(url)
                deadline: float = time.monotonic() + 60.0
                while not viewer.get_state().views and time.monotonic() < deadline:
                    time.sleep(0.25)
                assert viewer.get_state().views, f"{name}: the segment opened no view"
                pixels = settled_window(viewer, tmp_path / f"{name}.png").astype(np.int16)
                saturated[name] = float(((pixels.max(axis=2) - pixels.min(axis=2)) > 100).mean())
                logs = viewer.get_logs()
                assert not [entry.message for entry in logs if entry.level == "ERROR"], name
                if name == "canonical":
                    sog_decodes = [entry.message for entry in logs if entry.target == "gsplat_viewer::sog" and entry.message.startswith("SOG decode")]
    finally:
        server.terminate()
        server.wait(timeout=10)
    assert len(sog_decodes) == 2, sog_decodes
    assert saturated["canonical"] > 2 * saturated["stock"], saturated
