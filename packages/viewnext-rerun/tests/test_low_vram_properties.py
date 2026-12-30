"""Property tests of the low-VRAM runtime: exact maths for any sequence length, and weight moves that fail at any step."""

import gc
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st
from jaxtyping import Float, Float32, Int32
from torch import Tensor

from viewnext_rerun.runtime.fast_caption import FastGemmaCaptioner
from viewnext_rerun.runtime.low_vram import install_low_vram_attention, install_low_vram_mlp
from viewnext_rerun.runtime.memory import (
    HostSwap,
    MemoryManager,
    OnDemandGpu,
    PackedBlockSlabs,
    PartialHostSwap,
    pack_blocks,
    slot_tensor,
    tensor_slots,
)
from viewnext_rerun.runtime.placement import BlockStreamer

ROW_ALIGN: int = 64
"""The packed sequence is padded to a multiple of this; the padding is the attention's tail."""
MAX_ROWS: int = 26_816
"""The longest sequence of a render: a 56-frame window at 1376x768 with 4 references and 4 history frames.

(4 + 4 + 17 latents) * 43 * 24 rows, 13 four-frame latents * 4 frames * 2 * 2 register rows, and 768 text rows (the captioner's
token limit), padded. The 8-photo render of the benchmarks has 26,368. A prompt typed by hand has no limit.
"""


def near(step: int) -> st.SearchStrategy[int]:
    """Row counts on, just beside and one padding step beside a multiple of `step`."""
    offsets: st.SearchStrategy[int] = st.sampled_from((0, 1, -1, ROW_ALIGN, -ROW_ALIGN)) | st.integers(-ROW_ALIGN, ROW_ALIGN)
    return st.builds(lambda k, offset: min(max(k * step + offset, 1), MAX_ROWS), st.integers(0, MAX_ROWS // step), offsets)


ROWS: st.SearchStrategy[int] = st.one_of(
    st.integers(1, MAX_ROWS // ROW_ALIGN).map(lambda k: k * ROW_ALIGN),  # what a render really has
    near(4096),
    near(1024),
    st.integers(1, MAX_ROWS),
)
SEEDS: st.SearchStrategy[int] = st.integers(0, 2**32 - 1)


def _random(rows: int, columns: int, seed: int, device: str, dtype: torch.dtype) -> Float[Tensor, "rows columns"]:
    return torch.randn(rows, columns, device=device, dtype=dtype, generator=torch.Generator(device).manual_seed(seed))


def _blocks(name: str, module: torch.nn.Module) -> torch.nn.Module:
    block: torch.nn.Module = torch.nn.Module()
    block.add_module(name, module)
    dit: torch.nn.Module = torch.nn.Module()
    dit.add_module("blocks", torch.nn.ModuleList([block]))
    return dit


@torch.no_grad()
def _agreement(original: Callable[[], Tensor], low_vram: Callable[[], Tensor], *, repeat: bool) -> tuple[bool, bool]:
    """Whether `original` repeats itself and whether `low_vram` equals it, bit for bit.

    Only the answers leave this function: Hypothesis keeps the traceback of every failing example, and tensors in it would fill the GPU.
    """
    expected: Float[Tensor, "rows hidden"] = original()
    return not repeat or torch.equal(original(), expected), torch.equal(low_vram(), expected)


class MlpPair:
    """Upstream's MLP with its own forward and with the low-VRAM one, on the same weights."""

    def __init__(self, hidden: int, ffn: int, device: str) -> None:
        from diffsynth.models.minimax_h3_dit import MiniMaxH3MLP

        torch.manual_seed(0)
        self.hidden: int = hidden
        self.device: str = device
        self.mlp: Any = MiniMaxH3MLP(hidden, ffn).to(device, torch.bfloat16)
        self.original: Callable[..., Tensor] = self.mlp.forward
        assert install_low_vram_mlp(_blocks("mlp", self.mlp)) == 1

    def check(self, rows: int, seed: int, *, repeat: bool) -> None:
        x: Float[Tensor, "rows hidden"] = _random(rows, self.hidden, seed, self.device, torch.bfloat16)
        agreement: tuple[bool, bool] = _agreement(lambda: self.original(x), lambda: self.mlp(x), repeat=repeat)
        del x
        assert agreement[0], f"upstream's own MLP does not repeat itself at {rows} rows"
        assert agreement[1], f"the low-VRAM MLP differs from upstream's at {rows} rows"


class AttentionPair:
    """Upstream's attention with its own forward and with the low-VRAM one, on the same weights."""

    def __init__(self, hidden: int, heads: int, head_dim: int, rope_dim: int, device: str) -> None:
        from diffsynth.models.minimax_h3_dit import MiniMaxH3Attention

        torch.manual_seed(0)
        self.hidden: int = hidden
        self.rope_dim: int = rope_dim
        self.device: str = device
        self.attention: Any = MiniMaxH3Attention(hidden, heads, head_dim, 1e-5).to(device, torch.bfloat16)
        self.original: Callable[..., Tensor] = self.attention.forward
        assert install_low_vram_attention(_blocks("attn", self.attention)) == 1

    def check(self, rows: int, tail: int, rope: bool, seed: int, *, repeat: bool) -> None:
        used: int = max(rows - tail, 1)
        x: Float[Tensor, "rows hidden"] = _random(rows, self.hidden, seed, self.device, torch.bfloat16)
        freqs: Float32[Tensor, "rows rope"] | None = _random(rows, self.rope_dim, seed + 1, self.device, torch.float32) if rope else None
        bounds: Int32[Tensor, "3"] = torch.tensor([0, used, rows], dtype=torch.int32, device=self.device)
        call: dict[str, Any] = {"rope_freqs": freqs, "cu_seqlens": bounds, "max_seqlen": used}
        agreement: tuple[bool, bool] = _agreement(lambda: self.original(x, **call), lambda: self.attention(x, **call), repeat=repeat)
        del x, freqs, bounds, call
        assert agreement[0], f"upstream's own attention does not repeat itself at {rows} rows, tail {tail}"
        assert agreement[1], f"the low-VRAM attention differs from upstream's at {rows} rows, tail {tail}"


@pytest.fixture(scope="module")
def cpu_mlp() -> MlpPair:
    return MlpPair(16, 48, "cpu")


@pytest.fixture(scope="module")
def cpu_attention() -> AttentionPair:
    return AttentionPair(16, 2, 8, 4, "cpu")


@pytest.fixture(scope="module")
def cuda_mlp() -> Generator[MlpPair]:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    yield MlpPair(5376, 14336, "cuda")
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def cuda_attention() -> Generator[AttentionPair]:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from diffsynth.models import minimax_h3_dit

    from viewnext_rerun.kernels.attention import install_sdpa

    with pytest.MonkeyPatch.context() as patch:
        # `install_sdpa`, the kernel of the low-VRAM routes, sets these two for the whole process: put them back afterwards.
        for name in ("_SINGLE_SEQUENCE_ATTENTION", "_SINGLE_SEQUENCE_ATTEND"):
            patch.setattr(minimax_h3_dit, name, getattr(minimax_h3_dit, name))
        install_sdpa()
        yield AttentionPair(5376, 56, 128, 96, "cuda")
    torch.cuda.empty_cache()


@given(rows=ROWS, seed=SEEDS)
@example(rows=MAX_ROWS, seed=0)
def test_low_vram_mlp_is_exact_for_any_row_count(cpu_mlp: MlpPair, rows: int, seed: int) -> None:
    """Guards the arithmetic. Splitting the rows changed no bit on the CPU at small widths, so only the CUDA test below sees chunking."""
    cpu_mlp.check(rows, seed, repeat=False)


@given(rows=ROWS, tail=st.integers(0, ROW_ALIGN - 1), rope=st.booleans(), seed=SEEDS)
@example(rows=MAX_ROWS, tail=0, rope=True, seed=0)
def test_low_vram_attention_is_exact_for_any_row_count(cpu_attention: AttentionPair, rows: int, tail: int, rope: bool, seed: int) -> None:
    cpu_attention.check(rows, tail, rope, seed, repeat=False)


@pytest.mark.integration
@given(rows=ROWS, seed=SEEDS)
@example(rows=MAX_ROWS, seed=0)
@example(rows=5760, seed=0)
@example(rows=8064, seed=0)
@example(rows=17472, seed=0)
def test_low_vram_mlp_is_exact_on_cuda_at_the_real_widths(cuda_mlp: MlpPair, rows: int, seed: int) -> None:
    """The GPU's BF16 product depends on the row count: 4096-row chunks changed the result at 15 of 60 sizes on an RTX 5090,
    among them the three small examples."""
    cuda_mlp.check(rows, seed, repeat=True)


@pytest.mark.integration
@given(rows=ROWS, tail=st.integers(0, ROW_ALIGN - 1), rope=st.booleans(), seed=SEEDS)
@example(rows=MAX_ROWS, tail=0, rope=True, seed=0)
def test_low_vram_attention_is_exact_on_cuda_at_the_real_widths(cuda_attention: AttentionPair, rows: int, tail: int, rope: bool, seed: int) -> None:
    cuda_attention.check(rows, tail, rope, seed, repeat=True)


class FakeGpu:
    """Copies to a pretend GPU, and runs out of memory at a chosen copy."""

    def __init__(self) -> None:
        self.copies: list[Tensor] = []  # kept alive, so that a host tensor can never get the address of a dead copy
        self.left: int | None = None

    def fail_after(self, copies: int | None) -> None:
        self.left = copies

    def __call__(self, tensor: Tensor) -> Tensor:
        if self.left == 0:
            raise torch.OutOfMemoryError("the pretend GPU is full")
        if self.left is not None:
            self.left -= 1
        self.copies.append(tensor.detach().clone())
        return self.copies[-1]

    def holds(self, tensor: Tensor) -> bool:
        return any(tensor.data_ptr() == copy.data_ptr() for copy in self.copies)


class Weights:
    """A small model with one buffer and, when `tied`, two layers that share a weight; it knows its own values."""

    def __init__(self, layers: int, tied: bool) -> None:
        self.gpu: FakeGpu = FakeGpu()
        self.module: torch.nn.Module = torch.nn.Module()
        linears: list[torch.nn.Linear] = [torch.nn.Linear(4, 4, bias=False) for _ in range(layers)]
        for index, linear in enumerate(linears):
            torch.nn.init.constant_(linear.weight, index + 1.0)
        if tied:
            linears[-1].weight = linears[0].weight
        self.module.add_module("layers", torch.nn.ModuleList(linears))
        self.module.register_buffer("scale", torch.full((3,), 0.5))
        self.tied: bool = tied and layers > 1
        self.copies: int = layers + 1 - self.tied
        """Copies that one full move takes: tied weights move once."""
        self.expected: list[Tensor] = [tensor.clone() for tensor in self.tensors()]

    def tensors(self) -> list[Tensor]:
        return [slot_tensor(owner, name, is_parameter).detach() for owner, name, is_parameter in tensor_slots(self.module)]

    def check(self, *, on_gpu: bool) -> None:
        tensors: list[Tensor] = self.tensors()
        assert [self.gpu.holds(tensor) for tensor in tensors] == [on_gpu] * len(tensors)
        assert all(torch.equal(tensor, expected) for tensor, expected in zip(tensors, self.expected, strict=True))
        if self.tied:
            assert tensors[1].data_ptr() == tensors[-1].data_ptr()  # the first slot is the buffer


SHAPES: st.SearchStrategy[tuple[int, bool]] = st.tuples(st.integers(1, 4), st.booleans())
"""The arguments of `Weights`."""
FAILS_AFTER: st.SearchStrategy[int | None] = st.none() | st.integers(0, 5)
"""How many copies succeed before the next one fails; more than the model has means no failure."""


class BodyError(Exception):
    pass


@pytest.fixture(scope="module", autouse=True)
def _cheap_collects() -> Generator[None]:
    """A swap collects garbage at each new copy. Without PyTorch's own objects that takes no time."""
    gc.collect()
    gc.freeze()
    yield
    gc.unfreeze()


@given(shape=SHAPES, keep=st.booleans(), pack=st.booleans(), moves=st.lists(st.tuples(st.booleans(), FAILS_AFTER), max_size=8))
def test_a_host_swap_moves_all_weights_or_none(shape: tuple[int, bool], keep: bool, pack: bool, moves: list[tuple[bool, int | None]]) -> None:
    weights: Weights = Weights(*shape)
    gpu: FakeGpu = weights.gpu
    swap: HostSwap = HostSwap(
        weights.module, on_device=lambda _t: True, to_host=lambda t: t.detach().clone(), to_device=gpu, keep_host_copy=keep, pack_pinned=pack
    )
    swap.release()
    on_gpu: bool = False
    for restore, fails_after in [*moves, (True, None)]:
        gpu.fail_after(fails_after)
        if restore and not on_gpu:
            if fails_after is not None and fails_after < weights.copies:
                with pytest.raises(torch.OutOfMemoryError):
                    swap.restore()
            else:
                swap.restore()
                on_gpu = True
        elif not restore and on_gpu:
            swap.release()
            on_gpu = False
        weights.check(on_gpu=on_gpu)
    assert on_gpu


@given(
    shape=SHAPES,
    uses=st.lists(st.tuples(FAILS_AFTER, st.integers(1, 3), st.none() | st.integers(1, 3), st.booleans()), max_size=6),
)
def test_on_demand_weights_leave_the_gpu_after_any_failure(shape: tuple[int, bool], uses: list[tuple[int | None, int, int | None, bool]]) -> None:
    """Each use: the copies before a failure, the nesting depth, the depth whose body raises, and whether the offload callback raises."""
    weights: Weights = Weights(*shape)
    gpu: FakeGpu = weights.gpu
    callback_fails: list[bool] = [False]
    offloads: list[int] = []

    def on_offload() -> None:
        offloads.append(1)
        if callback_fails[0]:
            raise RuntimeError("offload callback")

    guard: OnDemandGpu = OnDemandGpu(weights.module, to_device=gpu, on_offload=on_offload)

    def use(depth: int, raises_at: int | None, level: int = 1) -> None:
        with guard.on_gpu():
            weights.check(on_gpu=True)
            if level == raises_at:
                raise BodyError
            if level < depth:
                try:
                    use(depth, raises_at, level + 1)
                except BodyError:
                    weights.check(on_gpu=True)  # the inner block failed, the outer one still needs its weights
                    raise
            weights.check(on_gpu=True)

    for fails_after, depth, raises_at, callback_fails[0] in [*uses, (None, 3, None, False)]:
        gpu.fail_after(fails_after)
        before: int = len(offloads)
        move_fails: bool = fails_after is not None and fails_after < weights.copies
        body_fails: bool = raises_at is not None and raises_at <= depth
        error: type[Exception] | None = RuntimeError if callback_fails[0] else torch.OutOfMemoryError if move_fails else BodyError if body_fails else None
        with ExitStack() as stack:
            if error is not None:
                stack.enter_context(pytest.raises(error))
            use(depth, raises_at)
        weights.check(on_gpu=False)
        assert len(offloads) == before + 1


@given(shape=SHAPES, captions=st.lists(st.tuples(FAILS_AFTER, st.booleans()), max_size=5))
def test_a_caption_that_fails_leaves_no_weights_on_the_gpu(shape: tuple[int, bool], captions: list[tuple[int | None, bool]]) -> None:
    from transformers import BatchFeature

    weights: Weights = Weights(*shape)
    generate_fails: list[bool] = [False]

    class Processor:
        def apply_chat_template(self, *_args: object, **_kwargs: object) -> BatchFeature:
            return BatchFeature({"input_ids": torch.zeros(1, 2, dtype=torch.long)})

        def batch_decode(self, tokens: Tensor, **_kwargs: object) -> list[str]:
            return [f"{tokens.shape[1]} tokens"]

    class Model:
        def generate(self, *, input_ids: Tensor, **_kwargs: object) -> Tensor:
            weights.check(on_gpu=True)
            if generate_fails[0]:
                raise torch.OutOfMemoryError("while generating")
            return torch.cat([input_ids, input_ids[:, :1]], dim=1)

    captioner: FastGemmaCaptioner = FastGemmaCaptioner(Path("unused"), device="cpu")
    captioner._processor, captioner._model = Processor(), Model()
    captioner._swap = HostSwap(weights.module, on_device=lambda _t: True, to_device=weights.gpu, keep_host_copy=True, pack_pinned=True)
    captioner._swap.release()
    for fails_after, generate_fails[0] in [*captions, (None, False)]:
        weights.gpu.fail_after(fails_after)
        if generate_fails[0] or (fails_after is not None and fails_after < weights.copies):
            with pytest.raises(torch.OutOfMemoryError):
                captioner([], attempts=1)
        else:
            assert captioner([], attempts=1) == "1 tokens"
        weights.check(on_gpu=False)


@given(shapes=st.tuples(SHAPES, SHAPES), tight=st.booleans(), failures=st.lists(st.tuples(FAILS_AFTER, FAILS_AFTER), max_size=4))
def test_the_dit_comes_back_whole_after_failed_restores(
    shapes: tuple[tuple[int, bool], tuple[int, bool]], tight: bool, failures: list[tuple[int | None, int | None]]
) -> None:
    """The resident DiT blocks leave for the captioner in one or two parts; a part that fails to return comes back at the next use."""
    primary: Weights = Weights(*shapes[0])
    overflow: Weights = Weights(*shapes[1])
    parts: tuple[Weights, Weights] = (primary, overflow)
    swaps: list[HostSwap] = [HostSwap(part.module, on_device=lambda _t: True, to_device=part.gpu, keep_host_copy=True) for part in parts]
    dit: PartialHostSwap = PartialHostSwap(swaps[0], swaps[1], name="dit", min_free_bytes=1, free_bytes=lambda: 0 if tight else 1, log=lambda _s: None)
    memory: MemoryManager = MemoryManager(available_bytes=lambda: 2**40, log=lambda _s: None)
    memory.register("dit", dit)

    def restore_fails() -> bool:
        """Whether the armed failures hit: only parts that are away move."""
        return any(
            part.gpu.left is not None and part.gpu.left < part.copies
            for part, away in zip(parts, (True, tight), strict=True)
            if away
        )

    for first, second in [*failures, (None, None)]:
        primary.gpu.fail_after(first)
        overflow.gpu.fail_after(second)
        with ExitStack() as stack:
            if restore_fails():
                stack.enter_context(pytest.raises(torch.OutOfMemoryError))
            with memory.released("dit"):
                primary.check(on_gpu=False)
        for part in parts:
            tensors: list[Tensor] = part.tensors()
            assert len({part.gpu.holds(tensor) for tensor in tensors}) == 1  # a part is never half here, half there
        for part in parts:
            part.gpu.fail_after(None)
        with memory.resident("dit"):
            primary.check(on_gpu=True)
            if tight:
                overflow.check(on_gpu=True)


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
