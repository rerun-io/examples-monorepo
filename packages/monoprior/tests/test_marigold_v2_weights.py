"""Marigold V2 with the released weights: the pixels of the authors' code, and one backbone behind all predictors."""

import gc
import os
import subprocess
import sys
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from jaxtyping import Float32, UInt8
from marigold_v2_assets import PHOTO_PATH, UPSTREAM_NAMES, load_upstream, skip_unless_it_can_run
from numpy import ndarray
from PIL import Image
from torch import Tensor

from monopriors.depth_utils import depth_to_points
from monopriors.models.marigold_v2 import (
    DEFAULT_BACKEND,
    DEFAULT_PRECISION,
    MARIGOLD_V2_OUTPUTS,
    MarigoldV2Backend,
    MarigoldV2Output,
    MarigoldV2Precision,
    shared_marigold_v2,
)
from monopriors.models.relative_depth import MarigoldV2RelativeConfig, RelativeDepthPrediction
from monopriors.models.surface_normal import MarigoldV2NormalConfig, SurfaceNormalPrediction

MAX_MEAN_DIFFERENCE: dict[MarigoldV2Precision, float] = {"nf4": 0.01, "fp8": 0.03}
"""On the raw scale [-1, 1]. bfloat16 rounding moves a pixel by 0.002-0.005 on average between kernels or library versions,
and 8-bit products move it by 0.01-0.02."""


@pytest.fixture
def photo() -> UInt8[ndarray, "h w 3"]:
    """The example room."""
    if not PHOTO_PATH.is_file():
        pytest.skip(f"{PHOTO_PATH} is missing (run _monoprior-download-single-image)")
    return np.asarray(Image.open(PHOTO_PATH).convert("RGB")).copy()


@pytest.mark.golden
@pytest.mark.parametrize(("backend", "precision"), [(DEFAULT_BACKEND, DEFAULT_PRECISION), ("torch", "fp8"), ("torch", "nf4")])
def test_all_outputs_match_the_authors_code(
    photo: UInt8[ndarray, "h w 3"], backend: MarigoldV2Backend, precision: MarigoldV2Precision, monkeypatch: pytest.MonkeyPatch
) -> None:
    skip_unless_it_can_run(backend, precision)
    upstream: ModuleType = load_upstream()
    monkeypatch.setattr(upstream, "visualize_all", lambda pixels: pixels)
    theirs: Any = upstream.MarigoldV2(upstream.BASE_MODEL_URI, upstream.MODEL_URI, torch.device("cuda"))
    expected: dict[str, Tensor] = {name: pixels.cpu() for name, pixels in theirs(Image.fromarray(photo)).items()}
    del theirs
    gc.collect()
    torch.cuda.empty_cache()

    actual: dict[MarigoldV2Output, Float32[Tensor, "3 h w"]] = shared_marigold_v2("cuda", backend, precision).predict_pixels(photo, MARIGOLD_V2_OUTPUTS)
    for output, pixels in actual.items():
        assert float((pixels.cpu() - expected[UPSTREAM_NAMES[output]]).abs().mean()) < MAX_MEAN_DIFFERENCE[precision], output


@pytest.mark.integration
def test_depth_and_normals_share_one_backbone_and_describe_one_scene(photo: UInt8[ndarray, "h w 3"]) -> None:
    skip_unless_it_can_run(DEFAULT_BACKEND, DEFAULT_PRECISION)
    depth_predictor = MarigoldV2RelativeConfig().setup(device="cuda")
    allocated: int = torch.cuda.memory_allocated()
    normal_predictor = MarigoldV2NormalConfig().setup(device="cuda")
    assert normal_predictor.model is depth_predictor.model and torch.cuda.memory_allocated() == allocated

    depth: RelativeDepthPrediction = depth_predictor(photo, None)
    normal: SurfaceNormalPrediction = normal_predictor(photo, None)
    # Two independent outputs of one photo: the normals of the unprojected depth must point where the normal output points.
    points: Float32[ndarray, "h w 3"] = depth_to_points(depth.depth[None], depth.K_33)
    step: int = 8
    right: ndarray = points[step:-step, 2 * step :] - points[step:-step, : -2 * step]
    down: ndarray = points[2 * step :, step:-step] - points[: -2 * step, step:-step]
    from_depth: ndarray = np.cross(down, right)
    from_depth /= np.linalg.norm(from_depth, axis=-1, keepdims=True)
    cosine: ndarray = (from_depth * normal.normal_hw3[step:-step, step:-step]).sum(axis=-1)
    assert np.nanmedian(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))) < 15.0


@pytest.mark.integration
@pytest.mark.parametrize("backend", ["tensorrt", "torch"])
def test_after_loading_no_photo_size_compiles_again_and_the_gpu_memory_stays_free(
    photo: UInt8[ndarray, "h w 3"], backend: MarigoldV2Backend
) -> None:
    """In a process of its own, because compiled code does not run under pytest's beartype."""
    skip_unless_it_can_run(backend, "fp8")
    script: str = """
import gc
import sys
import numpy as np
import torch
from PIL import Image
from monopriors.models.marigold_v2 import shared_marigold_v2

torch.cuda.init()
free = torch.cuda.mem_get_info()[0]
model = shared_marigold_v2("cuda", sys.argv[2])
assert model.backend == sys.argv[2]
for size in ((900, 1200), (1080, 1920), (1500, 400), (300, 300)):
    rgb = np.array(Image.open(sys.argv[1]).convert("RGB").resize(size[::-1]))
    with torch.compiler.set_stance("fail_on_recompile"):
        compiled = model.predict_pixels(rgb, ("depth", "normals"))
    with torch.compiler.set_stance("force_eager"):
        eager = model.predict_pixels(rgb, ("depth", "normals"))
        nudged = model.predict_pixels(rgb ^ 1, ("depth", "normals"))
    # Rounding differs between the two, and how far that moves the output depends on the photo and its size: as far as a
    # change of one gray level does.
    for output, pixels in compiled.items():
        moved = float((pixels - eager[output]).abs().mean())
        sensitivity = float((nudged[output] - eager[output]).abs().mean())
        assert moved < 2 * sensitivity, (size, output, moved, sensitivity)
unused = torch.cuda.max_memory_reserved() - torch.cuda.max_memory_allocated()
assert unused < 3 * 2**30, f"PyTorch's cache kept {unused / 2**30:.1f} GiB that nothing used"
del model, compiled, eager, nudged, pixels
gc.collect()
torch.cuda.empty_cache()
assert free - torch.cuda.mem_get_info()[0] < 2 * 2**30, (free, torch.cuda.mem_get_info()[0])
"""
    environment: dict[str, str] = {**os.environ, "PIXI_DEV_MODE": "0"}
    command: list[str] = [sys.executable, "-c", script, str(PHOTO_PATH), backend]
    result: subprocess.CompletedProcess[str] = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "recompile_limit" not in result.stderr
