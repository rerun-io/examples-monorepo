"""The vendored UniDepthV2 needs no training package, and predicts what upstream's code predicts."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import torch
from huggingface_hub import try_to_load_from_cache
from jaxtyping import Float32, UInt8
from rerun.chunk import RrdReader

from monopriors.third_party.unidepth import UniDepthPredictions, UniDepthV2
from monopriors.third_party.unidepth.model import REVISIONS

REFERENCE: Path = Path(__file__).parent / "reference_data" / "unidepth" / "upstream_vitl14.rrd"
"""Upstream at the commit in the package docstring, on the CPU: the example room at 300 x 200, with a predicted and with a given camera."""


def test_unidepth_loads_and_predicts_without_wandb_and_without_torch_hub() -> None:
    script: str = """
import sys
sys.modules["wandb"] = None  # an import raises ModuleNotFoundError
import torch
def refuse(*args, **kwargs):
    raise AssertionError("torch.hub fetches code at run time")
torch.hub.load = refuse
from monopriors.models.metric_depth import metric_predictor_defaults
from monopriors.models.relative_depth import relative_predictor_defaults
from monopriors.third_party.unidepth import UniDepthV2
UniDepthV2.from_pretrained = classmethod(lambda cls, backbone: cls("vits14").eval())  # random weights instead of a download
import numpy as np
rgb = np.zeros((40, 60, 3), dtype=np.uint8)
assert relative_predictor_defaults["unidepth-relative"].setup("cpu")(rgb, None).depth.shape == (40, 60)
assert metric_predictor_defaults["unidepth-metric"].setup("cpu")(rgb, np.eye(3, dtype=np.float32) * 50.0).depth_meters.shape == (40, 60)
"""
    result: subprocess.CompletedProcess[str] = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("height", "width"), [(300, 40), (30, 400)])
def test_a_photo_outside_the_allowed_ratios_keeps_its_size(height: int, width: int) -> None:
    prediction: UniDepthPredictions = UniDepthV2("vits14").eval().infer(torch.zeros((3, height, width), dtype=torch.uint8))
    assert prediction["depth"].shape == prediction["confidence"].shape == (1, 1, height, width)


@pytest.mark.golden
@pytest.mark.parametrize("camera", ["predicted_camera", "given_camera"])
def test_prediction_equals_upstream(camera: str) -> None:
    if not isinstance(try_to_load_from_cache("lpiccinelli/unidepth-v2-vitl14", "model.safetensors", revision=REVISIONS["vitl14"]), str):
        pytest.skip("lpiccinelli/unidepth-v2-vitl14 is not in the Hugging Face cache (run a UniDepth model once)")
    columns: dict[tuple[str, str], pa.Array] = {}
    for chunk in RrdReader(REFERENCE).stream().to_chunks():
        batch: pa.RecordBatch = chunk.to_record_batch()
        columns |= {(str(chunk.entity_path), name): batch.column(i)[0].values for i, name in enumerate(batch.schema.names) if ":" in name}

    def buffer(entity: str, component: str) -> np.ndarray:
        return columns[entity, component].flatten().to_numpy(zero_copy_only=False)

    rgb: UInt8[np.ndarray, "h w 3"] = buffer("/photo", "Image:buffer").astype(np.uint8).reshape(200, 300, 3)
    depth: Float32[np.ndarray, "h w"] = buffer(f"/{camera}/depth", "DepthImage:buffer").astype(np.uint8).view(np.float32).reshape(200, 300)
    K_33: Float32[np.ndarray, "3 3"] = buffer(f"/{camera}", "Pinhole:image_from_camera").reshape(3, 3).T.astype(np.float32).copy()
    model: UniDepthV2 = UniDepthV2.from_pretrained("vitl14")
    given: torch.Tensor | None = torch.from_numpy(K_33) if camera == "given_camera" else None
    prediction: UniDepthPredictions = model.infer(torch.from_numpy(rgb.transpose(2, 0, 1).copy()), given)
    np.testing.assert_allclose(prediction["depth"][0, 0].numpy(), depth, rtol=1e-4)
    if given is None:
        np.testing.assert_allclose(prediction["intrinsics"][0].numpy(), K_33, rtol=1e-5)
