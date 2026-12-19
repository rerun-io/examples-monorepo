"""Integration and golden GPU verification tests for viewnext-rerun."""

import os
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

GOLDEN_SCENE: str = "single-photo-image"
GOLDEN_SEED: int = 0
SERVICE_START_TIMEOUT_S: float = 900.0
RENDER_TIMEOUT_S: float = 900.0


@pytest.mark.integration
def test_weights_manifest_present_on_disk() -> None:
    from viewnext_rerun.download import REPOS, models_dir, problems

    models: Path = models_dir()
    if not models.is_dir():
        pytest.skip(f"needs the model weights in $VIEWNEXT_MODELS ({models}); fetch them with tools/download.py")
    for repo in REPOS:
        assert problems(models / repo.folder, repo.required) == []


@contextmanager
def served(data: Path) -> Generator[str, None, None]:
    """Run the service as a user runs it and yield its base URL."""
    import requests

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
    base: str = f"http://127.0.0.1:{port}"
    # A subprocess, not an app in this process: pytest-beartype then stays out of the code under test,
    # and the GPU memory goes back when the test ends.
    # HF_HUB_OFFLINE as the `viewnext-serve` task sets it: the service must start and caption without the Hub.
    service: subprocess.Popen[bytes] = subprocess.Popen([sys.executable, "-m", "viewnext_rerun.apis.serve"], env={**os.environ, "VIEWNEXT_PORT": str(port), "VIEWNEXT_DATA": str(data), "HF_HUB_OFFLINE": "1"})
    try:
        deadline: float = time.monotonic() + SERVICE_START_TIMEOUT_S
        while True:
            if service.poll() is not None:
                raise RuntimeError(f"the ViewNeXt service stopped with exit code {service.returncode} before it answered")
            try:
                requests.get(f"{base}/v1/account", timeout=5)
                break
            except requests.ConnectionError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"the ViewNeXt service did not answer on {base} in {SERVICE_START_TIMEOUT_S:.0f} s") from None
                time.sleep(1.0)
        yield base
    finally:
        service.terminate()
        try:
            service.wait(timeout=60)
        except subprocess.TimeoutExpired:
            service.kill()
            service.wait()


@pytest.mark.golden
def test_single_photo_render_matches_the_golden_views(tmp_path: Path) -> None:
    golden: Path = Path(os.environ.get("VIEWNEXT_GOLDEN_REF") or tmp_path / "unset.rrd")
    if not golden.is_file():
        pytest.skip(f"needs the .rrd that viewnext-run saved for an accepted {GOLDEN_SCENE} render in $VIEWNEXT_GOLDEN_REF (got {os.environ.get('VIEWNEXT_GOLDEN_REF')!r})")
    import io

    import numpy as np
    import torch
    from PIL import Image

    from viewnext_rerun.client import EXAMPLES, render
    from viewnext_rerun.download import models_dir
    from viewnext_rerun.rerun_log import logged_views

    if not models_dir().is_dir():
        pytest.skip(f"needs the model weights in $VIEWNEXT_MODELS ({models_dir()}); fetch them with tools/download.py")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU: the reference views come from the GPU route")
    reference: list[bytes] = logged_views(golden)
    views: Path = tmp_path / "views"
    with served(tmp_path / "data") as base:
        job = render(base, next(e for e in EXAMPLES if e.name == GOLDEN_SCENE), views, seed=GOLDEN_SEED, prompt=None, timeout_s=RENDER_TIMEOUT_S)
    assert job.status == "COMPLETED", job.error
    ours: list[Path] = sorted(views.glob("view-*.jpg"))
    assert len(ours) == len(reference) > 0
    for path, blob in zip(ours, reference, strict=True):
        assert np.array_equal(np.asarray(Image.open(path)), np.asarray(Image.open(io.BytesIO(blob)))), f"{path.name} differs from the golden view in {golden}"
