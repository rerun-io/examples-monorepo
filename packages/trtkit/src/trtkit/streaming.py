"""Models that wait in pinned host memory and stream through the GPU, one block at a time.

- :func:`stream_model` runs a whole model this way; between two calls the GPU holds nothing of it.
- :class:`BlockStreamer` is the part below it, for callers that decide themselves when the GPU buffers exist.

diffusers has the same as ``apply_group_offloading(use_stream=True)``, but in 0.43 its blocks can start before their weights
have arrived.
"""

import ctypes
import functools
import gc
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TypeAlias

import torch
from torch.utils.hooks import RemovableHandle

STREAM_SLOTS: int = 2
_PIN_ALIGN: int = 256
_SLAB_BYTES: int = 512 * 2**20
_BLOCK_ARENA_BYTES: int = 4 * 2**30
SlabSlotSpec: TypeAlias = tuple[int, int, tuple[int, ...], torch.dtype]


def tensor_slots(m: torch.nn.Module) -> list[tuple[torch.nn.Module, str, bool]]:
    return [s for o in m.modules() for s in (*((o, n, True) for n, p in o._parameters.items() if p is not None), *((o, n, False) for n, b in o._buffers.items() if b is not None))]


def slot_tensor(o: torch.nn.Module, name: str, is_parameter: bool) -> torch.Tensor:
    tensor: torch.Tensor | None = o._parameters[name] if is_parameter else o._buffers[name]
    assert tensor is not None
    return tensor


def point_slot(o: torch.nn.Module, name: str, is_parameter: bool, data: torch.Tensor) -> None:
    if is_parameter:
        param: torch.Tensor | None = o._parameters[name]
        assert param is not None
        param.data = data
    else:
        o._buffers[name] = data


def point_slots(layout: list[tuple[torch.nn.Module, str, bool]], tensors: list[torch.Tensor]) -> None:
    for (o, n, is_p), data in zip(layout, tensors, strict=True):
        point_slot(o, n, is_p, data)


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def pack_pinned_tensors(tensors: list[torch.Tensor]) -> list[torch.Tensor]:
    """Copy tensors into shared pinned host buffers and return one view per tensor, in the given order.

    PyTorch's pinned allocator rounds every allocation up to a power of two, which wasted about 11 GiB for
    the DiT and Gemma copies. Buffers of a power-of-two size, filled largest tensor first, leave only their
    tails unused. Without CUDA the buffers are pageable.
    """
    used: list[int] = []
    caps: list[int] = []
    place: dict[int, tuple[int, int]] = {}
    for i in sorted(range(len(tensors)), key=lambda i: tensors[i].nbytes, reverse=True):
        nbytes: int = tensors[i].nbytes
        b: int = next((b for b, u in enumerate(used) if u + nbytes <= caps[b]), len(used))
        if b == len(used):
            used.append(0)
            caps.append(max(_SLAB_BYTES, _next_pow2(nbytes)))
        place[i] = (b, used[b])
        used[b] += -(-nbytes // _PIN_ALIGN) * _PIN_ALIGN
    buffers: list[torch.Tensor] = [torch.empty(_next_pow2(u), dtype=torch.uint8, pin_memory=torch.cuda.is_available()) for u in used]
    views: list[torch.Tensor] = []
    for i, t in enumerate(tensors):
        b, offset = place[i]
        view: torch.Tensor = buffers[b][offset : offset + t.nbytes].view(t.dtype).view(t.shape)
        view.copy_(t.detach())
        views.append(view)
    return views


@dataclass(frozen=True, slots=True)
class PackedBlockSlabs:
    """Identical-layout blocks packed as contiguous per-block slices inside shared pinned host arenas."""

    slab_bytes: int
    """Byte length of one block's contiguous 1D uint8 slab."""
    layout: tuple[SlabSlotSpec, ...]
    """Per-tensor `(offset, nbytes, shape, dtype)` inside a block slab."""
    slabs: list[torch.Tensor]
    """One contiguous 1D uint8 pinned host slice per block."""
    views: list[list[torch.Tensor]]
    """Per-block tensor views carved out of `slabs`."""


def slice_slab_views(slab: torch.Tensor, layout: tuple[SlabSlotSpec, ...]) -> list[torch.Tensor]:
    """Carve typed tensor views out of a 1D uint8 slab (host or GPU) using `layout`."""
    views: list[torch.Tensor] = []
    for offset, nbytes, shape, dtype in layout:
        if nbytes == 0:
            views.append(torch.empty(shape, dtype=dtype, device=slab.device))
        else:
            views.append(slab[offset : offset + nbytes].view(dtype).view(shape))
    return views


def pack_block_slabs(blocks_tensors: Sequence[list[torch.Tensor]], packed: Callable[[int, list[torch.Tensor]], None] | None = None) -> PackedBlockSlabs:
    """Pack blocks with identical tensor layouts into contiguous per-block slices of shared pinned arenas.

    Each block gets one contiguous 1D uint8 slice so streaming transfers the whole block in a single
    `copy_(..., non_blocking=True)` DMA call, while sharing power-of-two arenas avoids per-tensor pinned rounding waste.

    `packed(index, views)` is called right after each block's copy, so that its owner can let go of the source before the next arena.

    Raises:
        ValueError: If the layouts differ, or the blocks have no tensors.
    """
    first: list[torch.Tensor] = blocks_tensors[0]
    specs: list[SlabSlotSpec] = []
    offset: int = 0
    for tensor in first:
        nbytes: int = tensor.nbytes
        specs.append((offset, nbytes, tuple(tensor.shape), tensor.dtype))
        if nbytes:
            offset += -(-nbytes // _PIN_ALIGN) * _PIN_ALIGN
    layout: tuple[SlabSlotSpec, ...] = tuple(specs)
    slab_bytes: int = offset
    for block_idx, tensors in enumerate(blocks_tensors[1:], start=1):
        if len(tensors) != len(first) or any(
            (t.nbytes, tuple(t.shape), t.dtype) != (s[1], s[2], s[3]) for t, s in zip(tensors, layout, strict=True)
        ):
            raise ValueError(f"block {block_idx} tensor layout differs from block 0")
    if not slab_bytes:
        raise ValueError("the blocks have no tensors to pack")
    arena_cap: int = max(_BLOCK_ARENA_BYTES, _next_pow2(slab_bytes))
    blocks_per_arena: int = max(1, arena_cap // slab_bytes)
    pin: bool = torch.cuda.is_available()
    slabs: list[torch.Tensor] = []
    views: list[list[torch.Tensor]] = []
    total_blocks: int = len(blocks_tensors)
    for start in range(0, total_blocks, blocks_per_arena):
        count: int = min(blocks_per_arena, total_blocks - start)
        arena_bytes: int = _next_pow2(count * slab_bytes)
        arena: torch.Tensor = torch.empty(arena_bytes, dtype=torch.uint8, pin_memory=pin)
        for local_idx in range(count):
            slab: torch.Tensor = arena[local_idx * slab_bytes : (local_idx + 1) * slab_bytes]
            block_views: list[torch.Tensor] = slice_slab_views(slab, layout)
            for view, src in zip(block_views, blocks_tensors[start + local_idx], strict=True):
                if src.nbytes:
                    view.copy_(src.detach())
                del src
            slabs.append(slab)
            views.append(block_views)
            if packed is not None:
                packed(start + local_idx, block_views)
    return PackedBlockSlabs(slab_bytes=slab_bytes, layout=layout, slabs=slabs, views=views)


def pack_blocks(blocks: Iterable[torch.nn.Module]) -> PackedBlockSlabs:
    """Move the tensors of identical blocks into `pack_block_slabs` slabs and point the blocks at them, one block after the other.

    A model never needs its size twice in RAM: only the arena that is being filled exists beside the old tensors.
    """
    layouts: list[list[tuple[torch.nn.Module, str, bool]]] = [tensor_slots(block) for block in blocks]
    sources: list[list[torch.Tensor]] = [[slot_tensor(*slot) for slot in layout] for layout in layouts]

    def let_go(index: int, views: list[torch.Tensor]) -> None:
        point_slots(layouts[index], views)
        sources[index].clear()

    return pack_block_slabs(sources, let_go)


class BlockStreamer:
    """Stream blocks from pinned host memory through `slots` GPU buffers ahead of compute.

    With `wrap`, the last blocks prefetch the first ones for the next forward pass and the hooks stay for good
    (the DiT). Without it, the stream ends at the last block and the caller calls `close()` after one pass.
    `host` is what `pack_blocks` returned for the streamed blocks; without it they are packed here.
    With `lazy_buffers`, GPU slot buffers are allocated on demand via `ensure_buffers()` and freed via
    `release_buffers()` so idle and non-DiT phases hold zero slot VRAM.
    """

    def __init__(
        self,
        blocks: torch.nn.ModuleList,
        streamed: tuple[int, ...],
        device: torch.device,
        slots: int = STREAM_SLOTS,
        *,
        host: PackedBlockSlabs | None = None,
        wrap: bool = True,
        lazy_buffers: bool = False,
    ) -> None:
        if wrap and len(streamed) % slots:
            raise ValueError(f"{len(streamed)} streamed blocks are not a multiple of {slots} slots")
        self.order: tuple[int, ...] = streamed
        self.device: torch.device = device
        self.slots: int = slots
        self.wrap: bool = wrap
        self.layout: list[list[tuple[torch.nn.Module, str, bool]]] = [tensor_slots(blocks[i]) for i in streamed]
        self.host: PackedBlockSlabs = host if host is not None else pack_blocks([blocks[i] for i in streamed])
        self.buffers: list[tuple[torch.Tensor, list[torch.Tensor]]] = []
        """Per slot, the GPU slab and the block's tensors in it."""
        self.owner: list[int | None] = [None] * slots
        self.ready: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(slots)]
        self.free: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(slots)]
        self.copy_stream: torch.cuda.Stream = torch.cuda.Stream(device)
        self.position: dict[int, int] = {idx: p for p, idx in enumerate(streamed)}
        self.handles: list[RemovableHandle] = []
        try:
            for idx in streamed:
                self.handles.append(blocks[idx].register_forward_pre_hook(functools.partial(self._before, idx)))
                # always_call: after a block raises, its parameters must point back at host memory, not at the shared GPU buffer.
                self.handles.append(blocks[idx].register_forward_hook(functools.partial(self._after, idx), always_call=True))
            if not lazy_buffers:
                self.ensure_buffers()
        except BaseException:
            self.close()  # nobody gets this streamer, so nobody else can take its hooks off the blocks
            raise

    def ensure_buffers(self) -> None:
        """Allocate the GPU streaming slot buffers if absent and prefetch the initial blocks."""
        if self.buffers:
            return
        slabs: list[torch.Tensor] = [torch.empty(self.host.slab_bytes, dtype=torch.uint8, device=self.device) for _ in range(self.slots)]
        # Set only now that all slabs exist: a list that is not empty means that every slot has its buffer.
        self.buffers = [(slab, slice_slab_views(slab, self.host.layout)) for slab in slabs]
        try:
            # The allocator may hand out memory that work queued on this stream still uses; the copies below run on another stream.
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            for idx in self.order[: self.slots]:
                self._fetch(idx)
        except BaseException:
            self.release_buffers()
            raise

    def release_buffers(self) -> None:
        """Drop the GPU streaming slot buffers while keeping the hooks and pinned host slabs intact."""
        if not self.buffers:
            return
        torch.cuda.synchronize(self.device)
        for layout, views in zip(self.layout, self.host.views, strict=True):
            point_slots(layout, views)
        self.owner = [None] * self.slots
        self.buffers = []

    def _fetch(self, index: int) -> None:
        slot = self.position[index] % self.slots
        self.owner[slot] = None  # until the new block is in: a copy that fails may have overwritten the old one
        self.copy_stream.wait_event(self.free[slot])
        with torch.cuda.stream(self.copy_stream):
            self.buffers[slot][0].copy_(self.host.slabs[self.position[index]], non_blocking=True)
            self.ready[slot].record(self.copy_stream)
        self.owner[slot] = index

    def _before(self, index: int, _block: torch.nn.Module, _args: tuple) -> None:
        self.ensure_buffers()
        slot = self.position[index] % self.slots
        if self.owner[slot] != index:
            self._fetch(index)
        torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
        point_slots(self.layout[self.position[index]], self.buffers[slot][1])

    def _after(self, index: int, _block: torch.nn.Module, _args: tuple, _out: object) -> None:
        slot = self.position[index] % self.slots
        self.free[slot].record(torch.cuda.current_stream(self.device))
        point_slots(self.layout[self.position[index]], self.host.views[self.position[index]])
        upcoming: int = self.position[index] + self.slots
        if self.wrap or upcoming < len(self.order):
            self._fetch(self.order[upcoming % len(self.order)])

    def close(self) -> None:
        """Remove the hooks, point every block back at host memory and drop the GPU buffers."""
        self.release_buffers()
        for handle in self.handles:
            handle.remove()
        self.handles = []


def stream_model(owner: torch.nn.Module, blocks: torch.nn.ModuleList) -> None:
    """Run ``owner`` on the GPU from now on, with ``blocks`` streamed and its other tensors moved as a whole.

    All weights move to packed pinned host memory. Between two calls the GPU holds nothing of the model, also after a call
    that failed (after Ctrl-C, from the next call on). Pre-hooks that other code registers on ``owner`` later run while the
    weights are on the GPU; forward hooks run after they have left.

    Args:
        owner: The model; its inputs must be on the GPU.
        blocks: Blocks of ``owner`` with equal tensor layouts, which run in their order, each once per call. A block must not
            return its own weights or a view of them: the next block's weights overwrite them.

    Raises:
        ValueError: If the tensor layouts of the blocks differ.
    """
    device: torch.device = torch.device("cuda")
    in_blocks: set[int] = {id(module) for module in blocks.modules()}
    rest: list[tuple[torch.nn.Module, str, bool]] = [slot for slot in tensor_slots(owner) if id(slot[0]) not in in_blocks]
    host: list[torch.Tensor] = pack_pinned_tensors([slot_tensor(*slot) for slot in rest])
    streamer: BlockStreamer = BlockStreamer(blocks, tuple(range(len(blocks))), device, wrap=False, lazy_buffers=True)
    point_slots(rest, host)

    def enter(_owner: torch.nn.Module, _args: tuple) -> None:
        leave(owner, (), None)  # a call that Ctrl-C ended left its weights on the GPU: PyTorch then skips `leave`
        point_slots(rest, [tensor.to(device, non_blocking=True) for tensor in host])
        streamer.ensure_buffers()

    def leave(_owner: torch.nn.Module, _args: tuple, _out: object) -> None:
        streamer.release_buffers()
        point_slots(rest, host)

    owner.register_forward_pre_hook(enter)
    owner.register_forward_hook(leave, always_call=True)


def release_pinned() -> None:
    """Give the pinned memory of models that nobody holds any more back to the system; PyTorch would keep it for later."""
    gc.collect()  # a streamed model and its hooks hold each other
    if torch.cuda.is_available():
        torch._C._host_emptyCache()


def disable_huge_pages() -> None:
    """Switch transparent huge pages off for this process and its threads.

    For a service that pins most of the host's memory: pinned pages cannot move. numpy asks for huge pages for large arrays,
    and the kernel then tries to move pages to make room, in vain, at every page fault. In ViewNeXt's studio, with about
    100 GB pinned, 8 large photos took 65 s before a render instead of 0.5 s.
    """
    pr_set_thp_disable: int = 41
    if ctypes.CDLL(None, use_errno=True).prctl(pr_set_thp_disable, 1, 0, 0, 0) != 0:
        error: int = ctypes.get_errno()
        raise OSError(error, f"prctl(PR_SET_THP_DISABLE): {os.strerror(error)}")
