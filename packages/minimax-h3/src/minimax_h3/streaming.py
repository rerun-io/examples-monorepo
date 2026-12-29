"""Models that stay in pinned RAM and visit the GPU one block at a time.

A twin of ``viewnext_rerun.runtime.placement.BlockStreamer``, which needs diffsynth to import. diffusers has the same as
``apply_group_offloading(use_stream=True)``, but in 0.43 its blocks can start before their weights have arrived.
"""

import functools
import gc

import torch
from torch import Tensor

SLOTS: int = 2
"""Blocks on the GPU at once: the one that runs and the one that loads."""
SLAB_BYTES: int = 2**29
"""Pinned RAM is taken in pieces of this size."""
ALIGN: int = 256
"""Every tensor in a slab starts at a multiple of this."""


def release_pinned() -> None:
    """Give back the pinned RAM of models that nobody holds any more; PyTorch would keep it for later."""
    gc.collect()  # the streamer's hooks and its model hold each other
    if torch.cuda.is_available():
        torch._C._host_emptyCache()


def tensors_of(module: torch.nn.Module) -> list[Tensor]:
    """Every parameter and buffer, always in the same order."""
    return [*module.parameters(), *module.buffers()]


class PinnedPool:
    """Pinned RAM in large slabs for many tensors.

    PyTorch rounds every pinned allocation up to a power of two, so tensors pinned one by one take up to twice their size: 37 GB
    for H3's 21. (A twin of ``viewnext_rerun.runtime.memory.pack_pinned_tensors``, which needs all tensors in RAM twice.)
    """

    def __init__(self) -> None:
        self.slabs: list[Tensor] = []
        self.used: list[int] = []

    def take(self, tensor: Tensor) -> Tensor:
        """Move a tensor into the pool, and at once let go of its old memory; the new memory, for the way back from the GPU."""
        size: int = tensor.nbytes
        place: int | None = next((i for i, slab in enumerate(self.slabs) if self.used[i] + size <= len(slab)), None)
        if place is None:
            place = len(self.slabs)
            self.slabs.append(torch.empty(max(SLAB_BYTES, size), dtype=torch.uint8, pin_memory=torch.cuda.is_available()))
            self.used.append(0)
        start: int = self.used[place]
        self.used[place] = start + -(-size // ALIGN) * ALIGN
        view: Tensor = self.slabs[place][start : start + size].view(tensor.dtype).view(tensor.shape)
        view.copy_(tensor.data)
        tensor.data = view
        return view


class BlockStreamer:
    """Runs ``owner.forward`` on the GPU with ``blocks`` streamed through two slots and the other tensors moved as a whole.

    The blocks must run in their order, each once per call. Between two calls the GPU holds nothing of the model.
    """

    def __init__(self, owner: torch.nn.Module, blocks: torch.nn.ModuleList) -> None:
        streamed: list[list[Tensor]] = [tensors_of(block) for block in blocks]
        in_blocks: set[int] = {id(tensor) for tensors in streamed for tensor in tensors}
        self.rest: list[Tensor] = [tensor for tensor in tensors_of(owner) if id(tensor) not in in_blocks]
        self.blocks: list[list[Tensor]] = streamed
        pool: PinnedPool = PinnedPool()
        self.host: list[list[Tensor]] = [[pool.take(tensor) for tensor in tensors] for tensors in streamed]
        self.rest_host: list[Tensor] = [pool.take(tensor) for tensor in self.rest]
        self.copies: torch.cuda.Stream = torch.cuda.Stream()
        self.slots: list[list[Tensor]] = []
        self.loaded: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(SLOTS)]
        self.used: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(SLOTS)]
        for index in range(len(streamed)):
            blocks[index].register_forward_pre_hook(functools.partial(self._before_block, index))
            blocks[index].register_forward_hook(functools.partial(self._after_block, index), always_call=True)
        owner.register_forward_pre_hook(self._before)
        owner.register_forward_hook(self._after, always_call=True)

    def _point(self, index: int, values: list[Tensor]) -> None:
        for tensor, value in zip(self.blocks[index], values, strict=True):
            tensor.data = value

    def _fetch(self, index: int) -> None:
        """Start to copy a block into its slot, once the block that used the slot before is done."""
        slot: int = index % SLOTS
        self.copies.wait_event(self.used[slot])
        with torch.cuda.stream(self.copies):
            for target, source in zip(self.slots[slot], self.host[index], strict=True):
                target.copy_(source, non_blocking=True)
        self.loaded[slot].record(self.copies)

    def _before(self, _owner: torch.nn.Module, _args: object) -> None:
        for tensor, value in zip(self.rest, self.rest_host, strict=True):
            tensor.data = value.to("cuda")
        self.slots = [[torch.empty_like(value, device="cuda") for value in self.host[slot]] for slot in range(SLOTS)]
        # The slots can be memory that earlier work on this stream still writes to.
        self.copies.wait_stream(torch.cuda.current_stream())
        for index in range(SLOTS):
            self._fetch(index)

    def _before_block(self, index: int, _block: torch.nn.Module, _args: object) -> None:
        torch.cuda.current_stream().wait_event(self.loaded[index % SLOTS])
        self._point(index, self.slots[index % SLOTS])

    def _after_block(self, index: int, _block: torch.nn.Module, _args: object, _output: object) -> None:
        self.used[index % SLOTS].record()
        self._point(index, self.host[index])
        if index + SLOTS < len(self.blocks):
            self._fetch(index + SLOTS)

    def _after(self, _owner: torch.nn.Module, _args: object, _output: object) -> None:
        torch.cuda.synchronize()  # nothing may read the slots any more when they are freed
        self.slots = []
        for tensor, value in zip(self.rest, self.rest_host, strict=True):
            tensor.data = value
