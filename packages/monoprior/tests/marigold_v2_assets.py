"""What the Marigold V2 tests share: the authors' module, the example photo, and when a test with the released weights must skip."""

import gc
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from trtkit.mxfp8 import mxfp8_works

from monopriors.models.marigold_v2 import (
    BASE_REPO_ID,
    BASE_REVISION,
    CHECKPOINT_FILES,
    MODEL_REPO_ID,
    MODEL_REVISION,
    MarigoldV2Backend,
    MarigoldV2Output,
    MarigoldV2Precision,
)
from monopriors.models.marigold_v2_engine import engine_path

PHOTO_PATH: Path = Path(__file__).parents[1] / "data/examples/single-image/room.jpg"
UPSTREAM_NAMES: dict[MarigoldV2Output, str] = {
    "depth": "Depth",
    "see_through_depth": "See-through Depth",
    "normals": "Normals",
    "albedo": "Albedo",
}
MIN_FREE_GIB: float = 26.0


def load_upstream() -> ModuleType:
    """The authors' inference module; skips without the packages of the monoprior environments."""
    for name in ("diffusers", "peft", "bitsandbytes"):
        pytest.importorskip(name, reason=f"Marigold V2 needs {name} (monoprior environments only)")
    path: Path = Path(__file__).parent / "reference_data/marigold_v2/upstream_inference.py"
    spec = importlib.util.spec_from_file_location("upstream_marigold_v2", path)
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def skip_unless_it_can_run(backend: MarigoldV2Backend, precision: MarigoldV2Precision) -> None:
    """Skip instead of downloading 46 GB, building an engine for 10 minutes, running out of GPU memory, or failing on a GPU without the product."""
    for name in ("diffusers", "peft", "bitsandbytes"):
        pytest.importorskip(name, reason=f"Marigold V2 needs {name} (monoprior environments only)")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    files: list[tuple[str, str, str]] = [(MODEL_REPO_ID, name, MODEL_REVISION) for name in CHECKPOINT_FILES.values()]
    files.append((BASE_REPO_ID, "transformer/diffusion_pytorch_model-00005-of-00005.safetensors", BASE_REVISION))
    for repo_id, filename, revision in files:
        if not isinstance(try_to_load_from_cache(repo_id, filename, revision=revision), str):
            pytest.skip(f"{repo_id}/{filename} is not in the Hugging Face cache (run monoprior-marigold-v2 once)")
    if backend == "tensorrt":
        pytest.importorskip("tensorrt", reason="needs TensorRT")
        if not engine_path().exists():
            pytest.skip("needs Marigold V2's TensorRT engine (run monoprior-marigold-v2-build-engine)")
    elif precision == "fp8" and not mxfp8_works():
        pytest.skip("needs a GPU that multiplies MXFP8 (Blackwell)")
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] / 2**30 < MIN_FREE_GIB:
        pytest.skip(f"Marigold V2 needs {MIN_FREE_GIB} GiB of free GPU memory")
