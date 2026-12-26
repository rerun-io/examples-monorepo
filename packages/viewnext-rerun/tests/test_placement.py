"""Route choice and the bf16-offload streaming plan (pure parts; the golden test runs the GPU parts)."""

import gc
from collections.abc import Callable
from typing import Any

import pytest
import torch

from viewnext_rerun.runtime.memory import PackedBlockSlabs, pack_blocks
from viewnext_rerun.runtime.placement import GIB, SMALL_GPU_ROUTE, BlockStreamer, plan_streaming, resolve_route

BLACKWELL, ADA = (12, 0), (8, 9)


def test_auto_keeps_everything_resident_on_a_big_gpu() -> None:
    assert resolve_route("auto", 121 * GIB, (12, 1)) == "bf16-resident"


def test_auto_takes_the_bakeoff_winner_on_a_small_gpu() -> None:
    assert resolve_route("auto", 32 * GIB, BLACKWELL) == SMALL_GPU_ROUTE == "bf16-low-vram"   # RTX 5090 default passing route


def test_auto_streams_plain_bf16_on_a_small_gpu_without_mxfp8() -> None:
    assert resolve_route("auto", 24 * GIB, ADA) == "bf16-offload"


def test_an_explicit_route_wins() -> None:
    assert resolve_route("bf16-offload", 32 * GIB, BLACKWELL) == "bf16-offload"
    assert resolve_route("bf16-resident", 32 * GIB, BLACKWELL) == "bf16-resident"
    assert resolve_route("bf16-fast", 32 * GIB, BLACKWELL) == "bf16-fast"


def test_an_explicit_fast_route_fails_at_start_without_mxfp8() -> None:
    with pytest.raises(ValueError, match="compute capability 12.0"):
        resolve_route("bf16-fast", 24 * GIB, ADA)


def test_an_unknown_route_fails_loudly() -> None:
    with pytest.raises(ValueError, match="VIEWNEXT_DIT_ROUTE"):
        resolve_route("int4", 32 * GIB, BLACKWELL)


def test_everything_resident_when_it_fits() -> None:
    plan = plan_streaming(num_blocks=4, block_bytes=10, other_bytes=5, budget_bytes=45)
    assert plan.resident == (0, 1, 2, 3) and plan.streamed == () and plan.gpu_bytes == 45


def test_leading_blocks_resident_and_the_rest_streamed_in_whole_slot_cycles() -> None:
    # 100 - 10 = 90 -> 9 blocks, minus 2 slots = 7 resident; 50 - 7 = 43 streamed is odd -> 6 resident, 44 streamed
    plan = plan_streaming(num_blocks=50, block_bytes=10, other_bytes=10, budget_bytes=100, slots=2)
    assert plan.resident == tuple(range(6)) and plan.streamed == tuple(range(6, 50))
    assert len(plan.streamed) % 2 == 0
    assert plan.gpu_bytes == 10 + (6 + 2) * 10 <= 100


def test_the_real_dit_at_20_gib() -> None:
    block: int = 385_300_000 * 2 + 30_000_000   # BF16 block linears + camera branch, norms, reduced AdaLN
    plan = plan_streaming(num_blocks=50, block_bytes=block, other_bytes=2 * GIB, budget_bytes=20 * GIB)
    assert 15 <= len(plan.resident) <= 25 and plan.gpu_bytes <= 20 * GIB


def test_no_room_for_the_slots() -> None:
    with pytest.raises(MemoryError):
        plan_streaming(num_blocks=50, block_bytes=10, other_bytes=95, budget_bytes=100, slots=2)


def test_an_odd_block_count_that_cannot_stream_in_whole_slot_cycles_raises_not_a_negative_block() -> None:
    # 5 blocks, 2 slots, room for the 2 slots only: streaming 4 would need 1 resident block, streaming 5 is not a
    # multiple of the slots; the old order of checks returned block -1 (= block 4 again) as streamed.
    with pytest.raises(MemoryError):
        plan_streaming(num_blocks=5, block_bytes=10, other_bytes=0, budget_bytes=20, slots=2)
    plan = plan_streaming(num_blocks=5, block_bytes=10, other_bytes=0, budget_bytes=30, slots=2)
    assert plan.resident == (0,) and plan.streamed == (1, 2, 3, 4)


def test_plan_streaming_allows_zero_resident_blocks_when_only_slots_fit() -> None:
    plan = plan_streaming(num_blocks=6, block_bytes=10, other_bytes=5, budget_bytes=25, slots=2)
    assert plan.resident == () and plan.streamed == (0, 1, 2, 3, 4, 5) and plan.gpu_bytes == 25


@pytest.mark.integration
def test_block_streamer_lazy_and_release_buffers_match_eager_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    torch.manual_seed(0)
    device = torch.device("cuda", 0)
    blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(64, 64), torch.nn.ReLU()) for _ in range(4)])
    x = torch.randn(8, 64, device=device)
    ref = x
    for blk in blocks:
        ref = blk.to(device)(ref)
        blk.to("cpu")

    streamer = BlockStreamer(blocks, (0, 1, 2, 3), device, slots=2, lazy_buffers=True)
    try:
        assert streamer.buffers == []
        streamer.ensure_buffers()
        assert len(streamer.buffers) == 2
        y = x
        for blk in blocks:
            y = blk(y)
        assert torch.equal(y, ref)
        streamer.release_buffers()
        assert streamer.buffers == []
        assert all(not p.is_cuda for p in blocks.parameters())
        # Auto-reacquires buffers on the next forward pass even without explicit ensure_buffers()
        y2 = x
        for blk in blocks:
            y2 = blk(y2)
        assert torch.equal(y2, ref)
    finally:
        streamer.close()


@pytest.mark.integration
def test_new_stream_buffers_wait_for_queued_work_that_still_reads_their_memory() -> None:
    """The allocator hands freed memory out again while queued work still reads it; that is safe on the same stream only."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    device = torch.device("cuda", 0)
    blocks = torch.nn.ModuleList([torch.nn.Linear(4096, 4096, bias=False) for _ in range(2)])  # 64 MiB each
    streamer = BlockStreamer(blocks, (0, 1), device, slots=2, lazy_buffers=True)
    try:
        busy = torch.randn(8192, 8192, device=device)
        torch.cuda.empty_cache()
        in_use: list[torch.Tensor] = [torch.full((4096, 4096), 7.0, device=device) for _ in range(2)]
        addresses: set[int] = {t.data_ptr() for t in in_use}
        copies: list[torch.Tensor] = [torch.empty_like(t) for t in in_use]
        torch.cuda.synchronize()
        for _ in range(20):
            busy = busy @ busy  # keeps the GPU busy, so that the reads below wait in the queue
        for copy, tensor in zip(copies, in_use, strict=True):
            copy.copy_(tensor)
        queued = torch.cuda.Event()
        queued.record()
        del tensor, in_use
        streamer.ensure_buffers()
        assert not queued.query()  # else the GPU was too fast for this test to show anything
        first_block: torch.nn.Module = blocks[0]
        first_block(torch.zeros(1, 4096, device=device))
        torch.cuda.synchronize()
        assert {slab.data_ptr() for slab, _views in streamer.buffers} == addresses
        assert all(bool((copy == 7.0).all()) for copy in copies)
    finally:
        streamer.close()


@pytest.mark.integration
@pytest.mark.parametrize("fails", ["second allocation", "first fetch", "constructor"])
def test_a_streamer_that_cannot_start_leaves_nothing_behind_and_works_next_time(fails: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    device = torch.device("cuda", 0)
    layers: list[torch.nn.Linear] = [torch.nn.Linear(4096, 4096, bias=False) for _ in range(4)]  # 64 MiB each
    blocks = torch.nn.ModuleList(layers)
    host: PackedBlockSlabs = pack_blocks(blocks)
    x = torch.randn(2, 4096, device=device)

    def use() -> torch.Tensor:
        y = x
        for block in blocks:
            y = block(y)
        return y

    with torch.no_grad():
        expected = x
        for layer in layers:
            expected = torch.nn.functional.linear(expected, layer.weight.to(device))
        gc.collect()
        torch.cuda.empty_cache()
        before: int = torch.cuda.memory_allocated()
        lazy: BlockStreamer | None = None if fails == "constructor" else BlockStreamer(blocks, (0, 1, 2, 3), device, host=host, lazy_buffers=True)
        real_empty: Callable[..., torch.Tensor] = torch.empty

        def full_gpu(*_args: object, **_kwargs: object) -> torch.Tensor:
            raise torch.OutOfMemoryError("no room")

        def room_for_one(*args: Any, **kwargs: Any) -> torch.Tensor:
            # Not a real cap on the memory: what an earlier test left in PyTorch's cache would still fit.
            monkeypatch.setattr(torch, "empty", full_gpu)
            return real_empty(*args, **kwargs)

        monkeypatch.setattr(*((torch.cuda, "stream", full_gpu) if fails == "first fetch" else (torch, "empty", room_for_one)))
        with pytest.raises(torch.OutOfMemoryError):
            if lazy is None:
                BlockStreamer(blocks, (0, 1, 2, 3), device, host=host, wrap=False)
            else:
                lazy.ensure_buffers()
        monkeypatch.undo()
        gc.collect()
        assert torch.cuda.memory_allocated() == before
        assert lazy is not None or not any(layer._forward_pre_hooks or layer._forward_hooks for layer in layers)

        streamer: BlockStreamer = lazy if lazy is not None else BlockStreamer(blocks, (0, 1, 2, 3), device, host=host, wrap=False)
        try:
            torch.testing.assert_close(use(), expected)
        finally:
            streamer.close()
        assert torch.cuda.memory_allocated() == before
        assert all(not parameter.is_cuda for parameter in blocks.parameters())
