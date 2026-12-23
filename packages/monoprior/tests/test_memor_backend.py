"""CPU contracts for Memor with fake checkpoint loaders."""

from collections.abc import Sequence
from dataclasses import replace
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch
from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError
from jaxtyping import Float32
from torch import Tensor

pytest.importorskip("memor", reason="Memor is installed only in monoprior environments")

from memor import GeometryDecoder, Memor  # noqa: E402

from monopriors.models.multiview.multiview_predictor import (  # noqa: E402
    CheckpointUnavailableError,
    MemorBackend,
    MemorConfig,
    MultiviewPredictor,
    MultiviewPredictorConfig,
)

CONFIG: MultiviewPredictorConfig = MultiviewPredictorConfig(
    model_name="memor", device="cpu", local_files_only=True, memor=MemorConfig(backend="exact_eager", pointmap_head="linear")
)


def test_memor_load_settings() -> None:
    assert MultiviewPredictorConfig().model_name == "loopmap"
    assert CONFIG.cache_key == replace(CONFIG, memor=replace(CONFIG.memor, metric=False, filter_edges=False)).cache_key
    assert CONFIG.cache_key != replace(CONFIG, memor=replace(CONFIG.memor, backend="auto")).cache_key
    assert CONFIG.cache_key != replace(CONFIG, memor=replace(CONFIG.memor, pointmap_head="dpt")).cache_key


class FakeSceneMemory:
    def __init__(self, images: Float32[Tensor, "views 3 h w"]) -> None:
        self.num_views, _, self.height, self.width = images.shape
        self.closed: bool = False

    def __enter__(self) -> "FakeSceneMemory":
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def extend(self, images: Float32[Tensor, "views 3 h w"]) -> None:
        assert not self.closed
        self.num_views += len(images)


class FakeMemor(torch.nn.Module):
    def build_memory(self, images: Float32[Tensor, "views 3 h w"], *, backend: str) -> FakeSceneMemory:
        assert backend == "exact_eager"
        return FakeSceneMemory(images)


class FakeGeometryDecoder(torch.nn.Module):
    def decode(
        self,
        memory: FakeSceneMemory,
        *,
        view_indices: Sequence[int] | None,
        metric: bool,
        relative_to_first_view: bool,
        filter_edges: bool,
    ) -> SimpleNamespace:
        assert relative_to_first_view and not memory.closed
        indices: Sequence[int] = range(memory.num_views) if view_indices is None else view_indices
        n, h, w = len(indices), memory.height, memory.width
        poses = torch.eye(4).repeat(n, 1, 1)
        poses[:, 0, 3] = torch.tensor(list(indices))
        intrinsics = torch.tensor([[400.0, 0, (w - 1) / 2], [0, 400.0, (h - 1) / 2], [0, 0, 1]]).repeat(n, 1, 1)
        mask = torch.ones((n, h, w), dtype=torch.bool)
        if filter_edges:
            mask[:, :, : w // 2] = False
        return SimpleNamespace(camera_to_world=poses, intrinsics=intrinsics, depth=torch.full((n, h, w), 2.0 if metric else 1.0), mask=mask)


@pytest.fixture
def predictor(monkeypatch: pytest.MonkeyPatch) -> MultiviewPredictor:
    expected: dict[str, object] = {
        "revision": "23cd35792ff576613a7a64a0e9e2d5674652c123",
        "device": "cpu",
        "local_files_only": True,
        "backend": "exact_eager",
    }

    def load_model(repo: str, **kwargs: object) -> FakeMemor:
        assert repo == "facebook/memor" and kwargs == expected
        return FakeMemor()

    def load_decoder(repo: str, **kwargs: object) -> FakeGeometryDecoder:
        assert repo == "facebook/memor" and kwargs == dict(expected, pointmap_head="linear")
        return FakeGeometryDecoder()

    monkeypatch.setattr(Memor, "from_pretrained", staticmethod(load_model))
    monkeypatch.setattr(GeometryDecoder, "from_pretrained", staticmethod(load_decoder))
    return MultiviewPredictor(CONFIG)


def test_memor_geometry(predictor: MultiviewPredictor) -> None:
    rgb = np.zeros((96, 128, 3), dtype=np.uint8)
    prediction = predictor([rgb, rgb.copy()], preprocessing_mode="crop")[0]
    camera = prediction.pinhole_param.intrinsics
    assert (camera.cx, camera.cy) == pytest.approx((64, 48))
    assert prediction.confidence_mask is None
    assert prediction.valid_mask is not None
    assert not prediction.valid_mask[:, :64].any()
    assert prediction.valid_mask[:, 64:].all()
    predictor.close()


def test_memor_stream(predictor: MultiviewPredictor) -> None:
    backend = predictor.backend
    assert isinstance(backend, MemorBackend)
    images = torch.zeros((2, 3, 32, 48))
    with backend.start_stream(images, CONFIG) as memory:
        assert memory.num_views == 2
        result = backend.extend_and_decode(memory, images, CONFIG)
        assert memory.num_views == 4
        assert result.depth.shape == (1, 2, 32, 48, 1)
        np.testing.assert_array_equal(result.cam_T_world_b34[0, :, 0, 3], [-2, -3])
        np.testing.assert_array_equal(result.intrinsic[0, 0, :2, 2], [24, 16])
        assert result.valid_mask is not None and not result.valid_mask.all()
        assert np.all(result.depth == 2)
        config = replace(CONFIG, memor=replace(CONFIG.memor, metric=False, filter_edges=False))
        selected = backend.extend_and_decode(memory, images, config, view_indices=[5, 1])
        np.testing.assert_array_equal(selected.cam_T_world_b34[0, :, 0, 3], [-5, -1])
        assert selected.valid_mask is not None and selected.valid_mask.all()
        assert np.all(selected.depth == 1)


@pytest.mark.parametrize("error", [LocalEntryNotFoundError, RepositoryNotFoundError])
def test_missing_checkpoint(monkeypatch: pytest.MonkeyPatch, error: type[Exception]) -> None:
    def missing(repo: str, **kwargs: object) -> None:
        if error is RepositoryNotFoundError:
            raise RepositoryNotFoundError(repo, response=httpx.Response(403, request=httpx.Request("GET", repo)))
        raise error(repo)

    monkeypatch.setattr(Memor, "from_pretrained", staticmethod(missing))
    with pytest.raises(CheckpointUnavailableError, match="facebook/memor.*gated.*loopmap.*vggt.*g3t"):
        MultiviewPredictor(CONFIG)
