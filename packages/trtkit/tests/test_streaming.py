"""Block streaming: packed pinned memory, a streamer that survives failures at any step, and whole models that leave the GPU."""

import gc
import re
import subprocess
import sys
import weakref
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st
from jaxtyping import Float32
from torch import Tensor

from trtkit import streaming
from trtkit.mxfp8 import Mxfp8Linear
from trtkit.streaming import (
    BlockStreamer,
    PackedBlockSlabs,
    pack_block_slabs,
    pack_blocks,
    pack_pinned_tensors,
    release_pinned,
    slot_tensor,
    stream_model,
    tensor_slots,
)


def test_pack_pinned_tensors_keeps_order_values_and_dtypes_in_few_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streaming, "_SLAB_BYTES", 4096)
    torch.manual_seed(0)
    tensors: list[torch.Tensor] = [
        torch.randint(0, 255, (3,), dtype=torch.uint8),
        torch.randn(700, dtype=torch.float32),
        torch.tensor(True),
        torch.randn((), dtype=torch.bfloat16),
        torch.empty(0, 5, dtype=torch.float32),
        torch.randn(40, 40, dtype=torch.float64),
        torch.arange(600, dtype=torch.int64).reshape(20, 30).t(),
        torch.randn(9, dtype=torch.complex128),
    ]

    views = pack_pinned_tensors(tensors)

    assert [(v.dtype, v.shape) for v in views] == [(t.dtype, t.shape) for t in tensors]
    assert all(torch.equal(v, t) for v, t in zip(views, tensors, strict=True))
    spans = sorted((v.untyped_storage().data_ptr(), v.data_ptr(), v.data_ptr() + v.nbytes) for v in views if v.nbytes)
    assert all(a[2] <= b[1] for a, b in zip(spans, spans[1:], strict=False) if a[0] == b[0])
    buffers: dict[int, int] = {v.untyped_storage().data_ptr(): v.untyped_storage().nbytes() for v in views if v.nbytes}
    assert sum(buffers.values()) < sum(1 << (t.nbytes - 1).bit_length() for t in tensors if t.nbytes)


def test_pack_block_slabs_packs_each_block_contiguously_in_shared_arenas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streaming, "_BLOCK_ARENA_BYTES", 8192)
    torch.manual_seed(0)
    blocks: list[list[torch.Tensor]] = [
        [torch.randn(17, 19, dtype=torch.bfloat16), torch.randn(31, dtype=torch.float32), torch.empty(0, 4, dtype=torch.float32)]
        for _ in range(5)
    ]
    packed: PackedBlockSlabs = pack_block_slabs(blocks)
    assert len(packed.slabs) == 5 and len(packed.views) == 5
    for orig_list, slab, view_list in zip(blocks, packed.slabs, packed.views, strict=True):
        assert slab.dtype == torch.uint8 and slab.ndim == 1 and slab.is_contiguous()
        assert slab.nbytes == packed.slab_bytes
        for orig, view in zip(orig_list, view_list, strict=True):
            assert view.dtype == orig.dtype and view.shape == orig.shape
            assert torch.equal(view, orig)
            if orig.nbytes:
                assert view.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    # Multiple blocks share fewer backing arenas than one per block
    arenas: set[int] = {s.untyped_storage().data_ptr() for s in packed.slabs}
    assert len(arenas) < len(blocks)


class FakeStream:
    """A stream that does its work at once."""

    def __init__(self, _device: torch.device) -> None:
        pass

    def step(self) -> None:
        pass

    def wait_event(self, _event: object) -> None:
        self.step()

    def wait_stream(self, _stream: object) -> None:
        self.step()


class FakeEvent:
    def record(self, stream: FakeStream) -> None:
        stream.step()


class FakeCuda:
    """`torch.cuda` as far as the streamer uses it, on the CPU, with allocations and copy steps that can run out."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.allocations: int | None = None
        self.steps: int | None = None
        real_empty: Callable[..., Tensor] = torch.empty

        def empty(*args: Any, **kwargs: Any) -> Tensor:
            self.allocations = self.count(self.allocations)
            return real_empty(*args, **kwargs)

        gpu: FakeCuda = self

        class CopyStream(FakeStream):
            def step(self) -> None:
                gpu.steps = gpu.count(gpu.steps)

        @contextmanager
        def stream(used: FakeStream) -> Generator[None]:
            used.step()
            yield

        patch.setattr(torch, "empty", empty)
        patch.setattr(torch.cuda, "Stream", CopyStream)
        patch.setattr(torch.cuda, "Event", FakeEvent)
        patch.setattr(torch.cuda, "stream", stream)
        patch.setattr(torch.cuda, "current_stream", FakeStream)
        patch.setattr(torch.cuda, "synchronize", lambda _device: None)

    @staticmethod
    def count(left: int | None) -> int | None:
        if left == 0:
            raise torch.OutOfMemoryError("the pretend GPU is full")
        return None if left is None else left - 1


@given(
    kept=st.booleans(),
    half=st.integers(1, 3),
    uses=st.lists(st.tuples(st.none() | st.integers(0, 2), st.none() | st.integers(0, 40), st.booleans()), max_size=6),
)
@example(kept=True, half=2, uses=[(1, None, False)])
@example(kept=False, half=2, uses=[(1, None, False)])
@example(kept=True, half=2, uses=[(None, 2, False)])
@example(kept=True, half=2, uses=[(None, 9, False)])  # block 2 is already in block 0's buffer when its copy fails
@torch.no_grad()
def test_a_streamer_works_again_after_any_failure(kept: bool, half: int, uses: list[tuple[int | None, int | None, bool]]) -> None:
    """Each use: the allocations and the copy steps before a failure, and whether the buffers are given back afterwards.

    `kept` is the DiT's streamer, which stays; the text encoder makes a new one for each use, on the same layers.
    """
    layers: list[torch.nn.Linear] = [torch.nn.Linear(4, 4, bias=False) for _ in range(2 * half)]
    blocks: torch.nn.ModuleList = torch.nn.ModuleList(layers)
    order: tuple[int, ...] = tuple(range(len(layers)))
    device: torch.device = torch.device("cpu")
    x: Float32[Tensor, "2 4"] = torch.randn(2, 4)

    def run() -> Tensor:
        y: Tensor = x
        for block in blocks:
            y = block(y)
        return y

    expected: Float32[Tensor, "2 4"] = run()
    host: PackedBlockSlabs = pack_blocks(blocks)
    addresses: list[int] = [views[0].data_ptr() for views in host.views]
    with pytest.MonkeyPatch.context() as patch:
        gpu: FakeCuda = FakeCuda(patch)
        dit: BlockStreamer | None = BlockStreamer(blocks, order, device, host=host, lazy_buffers=True) if kept else None
        for allocations, steps, give_back in [*uses, (None, None, True)]:
            had_buffers: bool = dit is not None and bool(dit.buffers)
            gpu.allocations, gpu.steps = allocations, steps
            streamer: BlockStreamer | None = dit
            try:
                if streamer is None:
                    streamer = BlockStreamer(blocks, order, device, host=host, wrap=False)
                else:
                    streamer.ensure_buffers()
            except torch.OutOfMemoryError:
                assert not had_buffers
                assert streamer is None or streamer.buffers == []
            else:
                try:
                    assert torch.equal(run(), expected)
                except torch.OutOfMemoryError:
                    assert allocations is not None or steps is not None
                if streamer is not dit:
                    streamer.close()
            gpu.allocations = gpu.steps = None
            if dit is not None and give_back:
                dit.release_buffers()
            assert [layer.weight.data_ptr() for layer in layers] == addresses
            assert all(len(layer._forward_pre_hooks) == len(layer._forward_hooks) == kept for layer in layers)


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


def test_packing_blocks_gives_each_blocks_old_memory_back_before_the_next_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """A model of 50 GB must not need 100 GB of RAM while it loads: parameters and buffers of a packed block are free at once."""
    monkeypatch.setattr(streaming, "_BLOCK_ARENA_BYTES", 1)  # an arena per block
    blocks: list[torch.nn.Module] = [torch.nn.BatchNorm1d(64) for _ in range(4)]
    old: list[weakref.ref[torch.UntypedStorage]] = [weakref.ref(slot_tensor(*slot).untyped_storage()) for block in blocks for slot in tensor_slots(block)]
    per_block: int = len(old) // len(blocks)
    alive: list[int] = []
    real_empty: Callable[..., Tensor] = torch.empty

    def empty(*args: Any, **kwargs: Any) -> Tensor:
        alive.append(sum(ref() is not None for ref in old) // per_block)
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", empty)
    pack_blocks(blocks)
    assert alive == [4, 3, 2, 1]


def test_blocks_without_tensors_are_refused() -> None:
    with pytest.raises(ValueError, match="no tensors"):
        pack_blocks([torch.nn.Identity(), torch.nn.Identity()])


@pytest.mark.parametrize("stopped_at", [0, 1, 3])
def test_a_streamer_that_is_stopped_while_it_takes_hold_of_the_blocks_lets_go_of_them(monkeypatch: pytest.MonkeyPatch, stopped_at: int) -> None:
    """The text encoder makes a streamer per caption on layers that stay loaded: a hook left on them would run in the next one."""
    FakeCuda(monkeypatch)
    blocks: torch.nn.ModuleList = torch.nn.ModuleList(torch.nn.Linear(4, 4, bias=False) for _ in range(4))

    def stop(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(blocks[stopped_at], "register_forward_hook", stop)  # just after its first hook
    with pytest.raises(KeyboardInterrupt):
        BlockStreamer(blocks, (0, 1, 2, 3), torch.device("cpu"), wrap=False)
    assert not any(block._forward_pre_hooks or block._forward_hooks for block in blocks)


class Stack(torch.nn.Module):
    """Eight 8-bit layers of 1 MB, between a scale and a shift of the model's own."""

    def __init__(self) -> None:
        super().__init__()
        generator: torch.Generator = torch.Generator().manual_seed(0)
        self.blocks: torch.nn.ModuleList = torch.nn.ModuleList(Mxfp8Linear(torch.randn(1024, 1024, generator=generator) / 32, None) for _ in range(8))
        self.scale: torch.nn.Parameter = torch.nn.Parameter(torch.full((1024,), 1.5, dtype=torch.bfloat16), requires_grad=False)
        self.shift: Tensor
        self.register_buffer("shift", torch.full((1024,), 0.25, dtype=torch.bfloat16))

    def forward(self, x: Tensor, fail: bool = False) -> Tensor:
        x = x * self.scale
        for index, block in enumerate(self.blocks):
            if fail and index == 3:
                raise ValueError("stopped in the middle")
            x = block(x)
        return x + self.shift


@pytest.mark.integration
def test_a_streamed_model_gives_the_same_result_and_leaves_the_gpu() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    x: Tensor = torch.randn(4, 1024, generator=torch.Generator().manual_seed(1)).to("cuda", torch.bfloat16)
    expected: Tensor = Stack().cuda()(x)
    gc.collect()
    torch.cuda.empty_cache()
    before: int = torch.cuda.memory_allocated()
    model: Stack = Stack()
    stream_model(model, model.blocks)
    # Small blocks run faster than they load: without the right waits most of these passes are wrong.
    assert all(torch.equal(model(x), expected) for _ in range(200))
    assert torch.cuda.memory_allocated() - before < 2**20  # no weights, only this test's own tensors


@pytest.mark.integration
def test_a_streamed_model_that_fails_leaves_the_gpu_and_works_next_time() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    x: Tensor = torch.ones(4, 1024, device="cuda", dtype=torch.bfloat16)
    model: Stack = Stack()
    stream_model(model, model.blocks)
    expected: Tensor = model(x)
    before: int = torch.cuda.memory_allocated()

    def stop(*_: object) -> None:
        raise ValueError("stopped at the start")

    for where in ("middle", "start"):
        hook = model.register_forward_pre_hook(stop) if where == "start" else None
        with pytest.raises(ValueError, match=where):
            model(x, fail=where == "middle")
        if hook is not None:
            hook.remove()
        gc.collect()
        assert torch.cuda.memory_allocated() == before
        assert not any(tensor.is_cuda for tensor in [*model.parameters(), *model.buffers()])
        assert torch.equal(model(x), expected)


@pytest.mark.integration
def test_a_streamed_model_works_after_ctrl_c() -> None:
    """PyTorch calls no forward hook after a KeyboardInterrupt, so the next call has to clean up."""
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    x: Tensor = torch.ones(4, 1024, device="cuda", dtype=torch.bfloat16)
    model: Stack = Stack()
    stream_model(model, model.blocks)
    expected: Tensor = model(x)
    before: int = torch.cuda.memory_allocated()

    def interrupt(*_: object) -> None:
        raise KeyboardInterrupt

    hook = model.blocks[3].register_forward_pre_hook(interrupt)
    with pytest.raises(KeyboardInterrupt):
        model(x)
    hook.remove()
    assert torch.equal(model(x), expected)
    gc.collect()
    assert torch.cuda.memory_allocated() == before


@pytest.mark.integration
def test_the_call_after_ctrl_c_holds_the_other_weights_once() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8) for _ in range(2)])
    model: torch.nn.Module = torch.nn.Sequential(torch.nn.Linear(4096, 4096, bias=False), blocks)
    big: int = 4096 * 4096 * 4
    model.forward = lambda x, stop=False: blocks[1](blocks[0](interrupt(x, stop)))  # type: ignore[method-assign]

    def interrupt(x: Tensor, stop: bool) -> Tensor:
        if stop:
            raise KeyboardInterrupt
        return x

    stream_model(model, blocks)
    x: Tensor = torch.ones(1, 8, device="cuda")
    x @ x.T  # cuBLAS takes 32 MiB with the first product and keeps them
    before: int = torch.cuda.memory_allocated()
    with pytest.raises(KeyboardInterrupt):
        model(x, stop=True)
    torch.cuda.reset_peak_memory_stats()
    model(x)
    assert torch.cuda.max_memory_allocated() - before < 1.5 * big


@pytest.mark.parametrize("allocations", [0, 1])
def test_a_model_that_does_not_fit_into_ram_keeps_no_hooks(monkeypatch: pytest.MonkeyPatch, allocations: int) -> None:
    model: torch.nn.Module = torch.nn.Module()
    blocks: torch.nn.ModuleList = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])
    model.add_module("blocks", blocks)
    model.add_module("head", torch.nn.Linear(4, 4))
    FakeCuda(monkeypatch).allocations = allocations
    with pytest.raises(torch.OutOfMemoryError):
        stream_model(model, blocks)
    assert not any(module._forward_pre_hooks or module._forward_hooks for module in model.modules())


def test_blocks_with_different_tensors_are_refused() -> None:
    model: torch.nn.Module = torch.nn.Module()
    blocks: torch.nn.ModuleList = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 5)])
    model.add_module("blocks", blocks)
    with pytest.raises(ValueError, match="block 1"):
        stream_model(model, blocks)


@pytest.mark.integration
def test_a_dropped_model_gives_its_pinned_memory_back() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")

    def pinned_kib() -> int:
        return int(Path("/proc/self/status").read_text().split("RssShmem:")[1].split()[0])

    release_pinned()
    before: int = pinned_kib()
    model: Stack | None = Stack()
    assert model is not None
    stream_model(model, model.blocks)
    assert pinned_kib() - before > 7 * 1024  # eight layers of 1 MB
    model = None
    release_pinned()
    assert pinned_kib() - before < 1024


def test_a_process_that_asks_gets_no_transparent_huge_pages() -> None:
    """In a child process, because the setting stays for the life of a process."""
    code: str = "from trtkit.streaming import disable_huge_pages; disable_huge_pages(); print(open('/proc/self/status').read())"
    status: str = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert re.search(r"^THP_enabled:\s+0$", status, re.MULTILINE)
