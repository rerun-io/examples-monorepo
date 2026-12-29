"""The block streaming on a small model on the GPU."""

from pathlib import Path

import pytest
import torch
from trtkit.mxfp8 import Mxfp8Linear

from minimax_h3.streaming import BlockStreamer, release_pinned

pytestmark = pytest.mark.integration


class Stack(torch.nn.Module):
    """Eight 8-bit layers of 1 MB."""

    def __init__(self) -> None:
        super().__init__()
        generator: torch.Generator = torch.Generator().manual_seed(0)
        self.blocks: torch.nn.ModuleList = torch.nn.ModuleList(Mxfp8Linear(torch.randn(1024, 1024, generator=generator) / 32, None) for _ in range(8))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def test_streamed_blocks_give_the_same_result_and_leave_the_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    x: torch.Tensor = torch.randn(4, 1024, generator=torch.Generator().manual_seed(1)).to("cuda", torch.bfloat16)
    expected: torch.Tensor = Stack().cuda()(x)
    torch.cuda.empty_cache()
    before: int = torch.cuda.memory_allocated()
    model: Stack = Stack()
    BlockStreamer(model, model.blocks)
    # Small blocks run faster than they load: without the right waits most of these passes are wrong.
    assert all(torch.equal(model(x), expected) for _ in range(200))
    assert torch.cuda.memory_allocated() - before < 2**20  # no weights, only this test's own tensors


def test_a_dropped_model_gives_its_pinned_ram_back() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")

    def pinned_kib() -> int:
        return int(Path("/proc/self/status").read_text().split("RssShmem:")[1].split()[0])

    release_pinned()
    before: int = pinned_kib()
    model: Stack | None = Stack()
    BlockStreamer(model, model.blocks)
    assert pinned_kib() - before > 7 * 1024  # eight layers of 1 MB
    model = None
    release_pinned()
    assert pinned_kib() - before < 1024
