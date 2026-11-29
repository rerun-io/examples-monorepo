"""rerun-canonical opens a catalog segment and draws extension data from it (the catalog lane of the canonical viewer).

A loopback stock `rerun server` serves the gsplat SOG fixture as a one-segment dataset: two SOG layers (`/v2`, `/v3`)
that only the gsplat extension decodes, and their decoded splats (`/expected`), which stock Rerun draws too. The canonical
viewer must decode both SOG layers from the catalog and draw more than twice the stock viewer's splat pixels.
"""

import contextlib
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.integration

FIXTURE: Path = Path(__file__).parents[2] / "gsplat-rust-renderer/crates/gsplat-viewer/tests/fixtures/sog_synthetic.rrd"


def segment_url(catalog: str, server: subprocess.Popen[bytes], log: Path) -> str:
    """The URL of the one segment of the server's `canonical` dataset, once the server answers; its log on failure.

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
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{catalog} did not answer (exit {server.poll()}):\n{log.read_text()[-2000:]}") from error
            time.sleep(0.2)
    dataset = next(dataset for dataset in datasets if dataset.entry_details().name == "canonical")
    (segment,) = dataset.segment_ids()
    return dataset.segment_url(segment)


def stop_process_group(process: subprocess.Popen[bytes], timeout_s: float = 10.0) -> bool:
    """Stop `process` and everything it started (it leads its own process group); True when something outlived SIGTERM.

    Terminating only the wrapper would orphan the real server: every run used to leave one behind. A group that is
    already gone (a server that exited at startup) counts as stopped, so the startup error stays the one reported.
    """
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    deadline: float = time.monotonic() + timeout_s
    if wait_for_group_exit(process, deadline):
        return False
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    wait_for_group_exit(process, time.monotonic() + 5.0)
    return True


def wait_for_group_exit(process: subprocess.Popen[bytes], deadline: float) -> bool:
    """Whether `process`'s group is empty before `deadline`."""
    while True:
        process.poll()  # reap the wrapper once it exits, so it does not keep the group alive as a zombie
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.1)


def test_canonical_viewer_draws_splats_from_a_catalog_segment(canonical_viewer: Path, tmp_path: Path) -> None:
    from canonical_viewer.pixels import STOCK_VIEWER, capture, free_port, spawn_viewer

    data: Path = tmp_path / "dataset"
    data.mkdir()
    shutil.copy(FIXTURE, data / FIXTURE.name)
    port: int = free_port()
    log: Path = tmp_path / "server.log"
    with log.open("wb") as output:
        # Its own process group: STOCK_VIEWER is the rerun-sdk entry-point wrapper, which runs the real binary as a child.
        server = subprocess.Popen([str(STOCK_VIEWER), "server", "--port", str(port), "-d", f"canonical={data}"],
                                  stdout=output, stderr=subprocess.STDOUT, start_new_session=True)  # fmt: skip
    saturated: dict[str, float] = {}
    sog_decodes: list[str] = []
    try:
        url: str = segment_url(f"rerun+http://127.0.0.1:{port}", server, log)
        for name, binary in (("canonical", canonical_viewer), ("stock", STOCK_VIEWER)):
            with spawn_viewer(binary, tmp_path / f"{name}-state") as viewer:
                viewer.open(url)
                deadline: float = time.monotonic() + 60.0
                while not viewer.get_state().views and time.monotonic() < deadline:
                    time.sleep(0.25)
                assert viewer.get_state().views, f"{name}: the segment opened no view"
                pixels = capture(viewer, None, tmp_path / f"{name}.png").astype(np.int16)
                saturated[name] = float(((pixels.max(axis=2) - pixels.min(axis=2)) > 100).mean())
                logs = viewer.get_logs()
                assert not [entry.message for entry in logs if entry.level == "ERROR"], name
                if name == "canonical":
                    sog_decodes = [entry.message for entry in logs if entry.target == "gsplat_viewer::sog" and entry.message.startswith("SOG decode")]
    finally:
        outlived: bool = stop_process_group(server)
    assert not outlived, f"the catalog server (process group {server.pid}) outlived the test"
    assert len(sog_decodes) == 2, sog_decodes
    assert saturated["canonical"] > 2 * saturated["stock"], saturated
