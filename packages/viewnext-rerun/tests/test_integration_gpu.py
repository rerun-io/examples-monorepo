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
GOLDEN_PHOTOS_TEMPLATE: str = "church-nave"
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
    """Run the service as a user runs it and yield its base URL; `$VIEWNEXT_GOLDEN_URL` names one that already runs."""
    import requests

    if running := os.environ.get("VIEWNEXT_GOLDEN_URL"):
        yield running.rstrip("/")
        return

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


@pytest.mark.integration
@pytest.mark.parametrize("fails_in", ["load", "run"])
def test_a_geometry_model_that_runs_out_of_memory_leaves_nothing_on_the_gpu(fails_in: str, tmp_path: Path) -> None:
    """The error itself must hold no GPU memory: the DiT goes back to the GPU while the error is still on its way up."""
    import torch
    from torch import nn

    from viewnext_rerun.runtime.memory import MemoryManager, ModuleSwap

    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    try:
        free: int = torch.cuda.mem_get_info()[0]
    except torch.AcceleratorError:  # too full for a CUDA context
        free = 0
    if free < 2**30:
        pytest.skip(f"needs 1 GiB of free GPU memory, got {free / 2**30:.1f}")
    layers: int = 8 if fails_in == "load" else 1
    weights = nn.ModuleList([nn.Linear(4096, 4096, bias=False) for _ in range(layers)])  # 64 MiB each
    before: int = torch.cuda.memory_allocated()
    memory: MemoryManager = MemoryManager()
    memory.register("dit", ModuleSwap(nn.Identity(), tmp_path))
    total: int = torch.cuda.get_device_properties(0).total_memory

    def run() -> None:
        kept: list[torch.Tensor] = []
        for _ in range(8):
            kept.append(torch.empty(64 * 2**20, dtype=torch.uint8, device="cuda"))
        raise AssertionError(f"{len(kept)} buffers fitted")

    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 300 * 2**20) / total)
    try:
        with pytest.raises(torch.OutOfMemoryError) as failure, memory.visiting("the test model", weights, 0):
            run()
        assert failure.value is not None  # the error is still alive here
        assert torch.cuda.memory_allocated() == before
        assert all(p.device.type == "cpu" for p in weights.parameters())
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)


@pytest.mark.golden
def test_several_photos_match_the_golden_geometry_of_every_model(tmp_path: Path) -> None:
    """A request without a choice gives DMap's geometry; LoopMap's and MapAnything's stay the same to the last bit."""
    folder: Path = Path(os.environ.get("VIEWNEXT_GOLDEN_GEOMETRY") or tmp_path / "unset")
    references: dict[str, Path] = {name: folder / f"{name}.rrd" for name in ("dmap", "loopmap", "mapanything")}
    if missing := [str(path) for path in references.values() if not path.is_file()]:
        pytest.skip(f"needs the .rrd files of accepted `viewnext-run --template {GOLDEN_PHOTOS_TEMPLATE} --geometry <model>` runs in $VIEWNEXT_GOLDEN_GEOMETRY: {missing}")
    import numpy as np

    from viewnext_rerun.client import lift_photos, template_project
    from viewnext_rerun.project import made_by
    from viewnext_rerun.rerun_log import logged_placements, logged_points
    from viewnext_rerun.studio import photo_bytes

    views = template_project(GOLDEN_PHOTOS_TEMPLATE)["views"]
    names, photos = [view["name"] for view in views], [photo_bytes(view) for view in views]
    with served(tmp_path / "data") as base:
        answers = {model: lift_photos(base, names, photos, choice) for model, choice in (("dmap", None), ("loopmap", "loopmap"), ("mapanything", "mapanything"))}
    for model, lifts in answers.items():
        reference = logged_points(references[model])
        assert len(lifts) == len(reference) == len(views)
        for lift, points, (c2w, scale) in zip(lifts, reference, logged_placements(references[model]), strict=True):
            assert made_by({"header": lift.header}) == model
            if model == "dmap":  # its solver differs between two runs in the last digits
                np.testing.assert_allclose(np.asarray(lift.header["c2w"]), c2w, atol=1e-2)
                assert lift.header["scale"] == pytest.approx(scale, rel=1e-2)
                continue
            assert np.array_equal(lift.points * lift.header["scale"], points), f"{model}: the points differ from {references[model]}"
            assert np.array_equal(np.asarray(lift.header["c2w"]), c2w), f"{model}: a camera differs from {references[model]}"
            assert lift.header["scale"] == scale, f"{model}: a photo's scale differs from {references[model]}"
