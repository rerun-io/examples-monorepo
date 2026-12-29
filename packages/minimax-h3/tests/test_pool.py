"""Packing tensors into large pieces of pinned RAM."""

import pytest
import torch

from minimax_h3 import streaming
from minimax_h3.streaming import PinnedPool


def test_tensors_keep_their_values_and_share_slabs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streaming, "SLAB_BYTES", 4096)
    generator: torch.Generator = torch.Generator().manual_seed(0)
    shapes: list[tuple[int, ...]] = [(100, 3), (7,), (), (1, 900), (2000,), (30, 30)]  # the 2000 floats need a slab of their own
    originals: list[torch.Tensor] = [torch.randn(shape, generator=generator) for shape in shapes] + [torch.ones(5, dtype=torch.float8_e4m3fn)]
    tensors: list[torch.Tensor] = [torch.nn.Parameter(tensor.clone(), requires_grad=False) for tensor in originals]
    pool: PinnedPool = PinnedPool()
    views: list[torch.Tensor] = [pool.take(tensor) for tensor in tensors]
    for tensor, view, original in zip(tensors, views, originals, strict=True):
        assert torch.equal(tensor.view(torch.uint8) if tensor.ndim else tensor, original.view(torch.uint8) if tensor.ndim else original)
        assert tensor.data_ptr() == view.data_ptr() and view.data_ptr() % 256 == pool.slabs[0].data_ptr() % 256
    assert len(pool.slabs) == 4  # 4096 bytes hold 300 + 7 + 1 floats and one more tensor at most
