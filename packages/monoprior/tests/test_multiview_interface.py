"""What a consumer reads from any multi-view backend, without knowing which one it is."""

from typing import get_args

import numpy as np
import pytest
import torch
from conftest import integration, requires_cuda

from monopriors.gradio_ui._multiview_common import MULTIVIEW_CHOICES
from monopriors.models.multiview.multiview_predictor import (
    BACKENDS,
    BackendUnavailableError,
    CheckpointUnavailableError,
    MultiviewBackend,
    MultiviewModelName,
    MultiviewPredictor,
    MultiviewPredictorConfig,
)

GIB: int = 2**30


def test_every_backend_states_its_facts() -> None:
    assert set(BACKENDS) == set(get_args(MultiviewModelName))
    labels = [backend.label for backend in BACKENDS.values()]
    assert len(set(labels)) == len(labels) and all(labels)
    for backend in BACKENDS.values():
        assert GIB < backend.gpu_bytes(2) <= backend.gpu_bytes(8) <= backend.gpu_bytes(30) < 32 * GIB


def test_the_gpu_need_is_the_measured_peak_with_a_margin() -> None:
    class Measured(BACKENDS["vggt"]):
        gpu_peaks_gib = {2: 4.0, 10: 8.0, 30: 10.0}

    needs = [Measured.gpu_bytes(count) / GIB for count in (1, 2, 6, 30, 50)]
    assert needs == pytest.approx([4.4, 4.4, 6.6, 11.0, 13.2])


def test_the_apps_show_the_labels() -> None:
    assert [(backend.label, name) for name, backend in BACKENDS.items()] == MULTIVIEW_CHOICES


@pytest.mark.parametrize("backend", [BACKENDS["vggt"], BACKENDS["g3t"], BACKENDS["loopmap"], BACKENDS["mapanything"]])
def test_weights_are_fetched_without_loading_the_model(monkeypatch: pytest.MonkeyPatch, backend: type[MultiviewBackend]) -> None:
    asked: list[tuple[str, bool]] = []

    def download(repo_id: str, filename: str, *, revision: str | None = None, local_files_only: bool = False) -> str:
        asked.append((filename, local_files_only))
        return filename

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    backend.fetch_weights()
    assert asked == [("config.json", False), ("model.safetensors", False)]


@pytest.mark.parametrize("name", ["vggt", "g3t", "loopmap", "mapanything"])
def test_missing_weights_have_one_error_type_that_names_the_repo_and_the_way_out(monkeypatch: pytest.MonkeyPatch, name: MultiviewModelName) -> None:
    from huggingface_hub.errors import LocalEntryNotFoundError

    def missing(repo_id: str, *_args: object, **_kwargs: object) -> str:
        raise LocalEntryNotFoundError(f"{repo_id} is not in the local cache")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", missing)
    with pytest.raises(CheckpointUnavailableError, match="model-name") as failure:
        BACKENDS[name].fetch_weights(local_files_only=True)
    assert "hf auth login" in failure.value.reason and "model-name" not in failure.value.reason


@integration
@requires_cuda
@pytest.mark.parametrize("name", get_args(MultiviewModelName))
def test_a_parked_backend_frees_the_gpu_and_works_again(name: MultiviewModelName) -> None:
    noise = np.random.default_rng(0).integers(0, 256, size=(60, 100, 3), dtype=np.uint8)
    texture = torch.nn.functional.interpolate(torch.from_numpy(noise).permute(2, 0, 1)[None].float(), size=(480, 800), mode="bicubic").clamp(0, 255)
    photos = [np.ascontiguousarray(texture[0].permute(1, 2, 0).byte().numpy()[:, x : x + 640]) for x in (0, 40)]
    before: int = torch.cuda.memory_allocated()
    try:
        predictor = MultiviewPredictor(MultiviewPredictorConfig(model_name=name, local_files_only=True))
    except BackendUnavailableError as error:
        pytest.skip(str(error))
    try:
        first = predictor(photos)
        assert torch.cuda.memory_allocated() - before > GIB
        predictor.to("cpu")
        torch.cuda.empty_cache()
        assert torch.cuda.memory_allocated() - before < GIB // 10
        predictor.to("cuda")
        for one, again in zip(first, predictor(photos), strict=True):
            np.testing.assert_allclose(np.median(again.depth_map), np.median(one.depth_map), rtol=1e-2)
    finally:
        predictor.close()
