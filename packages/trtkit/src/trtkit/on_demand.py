"""Models that wait in host memory and visit the GPU as a whole, for one phase of a run.

- :class:`OnDemandGpu` is a guard for ``with`` blocks: after the block, after an error and after Ctrl-C the GPU is free again.
- :class:`HostSwap` is the part below it, for callers whose visits do not fit a ``with`` block.

:mod:`trtkit.streaming` is for models that do not fit as a whole.
"""

import gc
import traceback
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from typing import TypeAlias

import torch

from trtkit.streaming import pack_pinned_tensors, point_slot, slot_tensor, tensor_slots

_SlotKey: TypeAlias = tuple[int, str, bool]
_TensorSig: TypeAlias = tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype]


def clear_error_frames(error: BaseException) -> None:
    """Drop the locals of all frames of `error` and of the errors it was raised from: they hold a failed run's tensors."""
    pending: list[BaseException | None] = [error]
    seen: set[int] = set()
    while pending:
        link: BaseException | None = pending.pop()
        if link is not None and id(link) not in seen:
            seen.add(id(link))
            traceback.clear_frames(link.__traceback__)
            pending += [link.__cause__, link.__context__]


def empty_cache(*, collect: bool = True) -> None:
    if collect:
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _host_copy(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().to("cpu")


class HostSwap:
    """Move a module's device tensors to host copies and back, repointing the module's slots in place."""

    def __init__(
        self,
        module: torch.nn.Module,
        on_device: Callable[[torch.Tensor], bool] = lambda t: t.is_cuda,
        to_host: Callable[[torch.Tensor], torch.Tensor] = _host_copy,
        to_device: Callable[[torch.Tensor], torch.Tensor] | None = None,
        keep_host_copy: bool = False,
        exclude: Iterable[torch.nn.Module] = (),
        pack_pinned: bool = False,
    ) -> None:
        self.module, self.on_device, self.to_host = module, on_device, to_host
        self.to_device: Callable[[torch.Tensor], torch.Tensor] = to_device if to_device is not None else (lambda t: t.to("cuda"))
        self.keep_host_copy: bool = keep_host_copy
        self.pack_pinned: bool = pack_pinned
        self._excluded: set[int] = {id(m) for root in exclude for m in root.modules()}
        self.host: dict[_SlotKey, torch.Tensor] = {}
        self.released: list[tuple[torch.nn.Module, str, bool, _SlotKey]] = []

    def _device_slots(self) -> tuple[list[tuple[torch.nn.Module, str, bool, _SlotKey]], dict[_SlotKey, torch.Tensor]]:
        """The slots to repoint with the key of their host copy, and the tensors that have no host copy yet."""
        first_slot: dict[_TensorSig, _SlotKey] = {}
        moving: list[tuple[torch.nn.Module, str, bool, _SlotKey]] = []
        missing: dict[_SlotKey, torch.Tensor] = {}
        for owner, name, is_p in tensor_slots(self.module):
            t: torch.Tensor = slot_tensor(owner, name, is_p)
            if id(owner) in self._excluded or not self.on_device(t):
                continue
            key: _SlotKey = (id(owner), name, is_p)
            # Tied weights share one storage and get one host copy, so they stay tied. Empty tensors all
            # report data_ptr 0 without being tied.
            canonical: _SlotKey = first_slot.setdefault((t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype), key) if t.numel() else key
            if canonical not in self.host:
                missing.setdefault(canonical, t)
            moving.append((owner, name, is_p, canonical))
        return moving, missing

    def release(self) -> None:
        # Every slot is read before any is repointed: tied slots can share one Parameter, and repointing it
        # through the first slot changes the tensor the second one reports.
        moving, missing = self._device_slots()
        copies: list[torch.Tensor] = pack_pinned_tensors(list(missing.values())) if self.pack_pinned else [self.to_host(t) for t in missing.values()]
        self.host.update(zip(missing, copies, strict=True))
        del missing
        for owner, name, is_p, canonical in moving:
            point_slot(owner, name, is_p, self.host[canonical])
        self.released.extend(moving)
        # New host copies mean the sources just lost their last slot, and a collect frees the ones that sit in
        # cycles (from_pretrained leaves some). With a kept copy, later releases only repoint, and skipping the
        # collect there saves about 0.3 s per caption.
        empty_cache(collect=bool(copies))

    def restore(self) -> None:
        on_device: dict[_SlotKey, torch.Tensor] = {}
        try:
            for owner, name, is_p, canonical in self.released:
                if canonical not in on_device:
                    on_device[canonical] = self.to_device(self.host[canonical])
                point_slot(owner, name, is_p, on_device[canonical])
            if any(t.is_cuda for t in on_device.values()):
                # Copies from pinned memory are asynchronous: wait, so the caller's timing and free-memory readings are true.
                torch.cuda.synchronize()
        except BaseException:
            # A failed load (e.g. CUDA OOM midway) must leave nothing on the device and keep `self.released` intact.
            for owner, name, is_p, canonical in self.released:
                point_slot(owner, name, is_p, self.host[canonical])
            on_device.clear()
            empty_cache(collect=False)
            raise
        self.released = []
        if not self.keep_host_copy:
            self.host = {}
            gc.collect()


class OnDemandGpu:
    """Keep a module in packed pinned host memory and move it to the GPU only inside `on_gpu()` blocks.

    Blocks may be nested; the outermost one moves the weights. An error that leaves a block gives up the tensors that its frames
    hold. `on_offload` runs each time after the weights have left; modules in `exclude` stay where they are.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        device: torch.device | str = "cuda",
        to_device: Callable[[torch.Tensor], torch.Tensor] | None = None,
        on_offload: Callable[[], None] | None = None,
        exclude: Iterable[torch.nn.Module] = (),
    ) -> None:
        dev: torch.device = torch.device(device)
        self._swap: HostSwap = HostSwap(
            module,
            on_device=lambda _t: True,
            to_device=to_device if to_device is not None else (lambda t: t.to(dev, non_blocking=True)),
            keep_host_copy=True,
            exclude=exclude,
            pack_pinned=True,
        )
        self._on_offload: Callable[[], None] | None = on_offload
        self._depth: int = 0
        self._swap.release()
        if self._on_offload is not None:
            self._on_offload()

    @contextmanager
    def on_gpu(self) -> Generator[None]:
        if self._depth == 0:
            try:
                self._swap.restore()
            except BaseException:
                if self._on_offload is not None:
                    self._on_offload()
                empty_cache(collect=False)
                raise
        self._depth += 1
        try:
            yield
        except Exception as error:
            clear_error_frames(error)
            raise
        finally:
            self._depth -= 1
            if self._depth == 0:
                self._swap.release()
                if self._on_offload is not None:
                    self._on_offload()
                empty_cache(collect=False)
