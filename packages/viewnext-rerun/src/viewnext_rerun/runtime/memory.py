"""Swappable model memory management for unified and discrete GPUs."""

import gc
import threading
import time
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import torch
from safetensors.torch import load_file, save_file

GIB: int = 2**30
COMPLETE: str = "COMPLETE"
_PIN_ALIGN: int = 256
_SLAB_BYTES: int = 512 * 2**20
_SlotKey: TypeAlias = tuple[int, str, bool]
_TensorSig: TypeAlias = tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype]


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


@runtime_checkable
class Swappable(Protocol):
    def release(self) -> None: ...
    def restore(self) -> None: ...


def _cgroup_dir() -> Path | None:
    try:
        line: str = Path("/proc/self/cgroup").read_text().splitlines()[0]
    except (OSError, IndexError):
        return None
    folder: Path = Path("/sys/fs/cgroup") / line.split("::", 1)[-1].lstrip("/")
    return folder if (folder / "memory.max").exists() else None


def cgroup_headroom(limit: str, stat: str) -> int | None:
    if limit == "max":
        return None
    used: dict[str, int] = {k: int(v) for line in stat.splitlines() for k, v in [line.split()]}
    return int(limit) - used.get("anon", 0) - used.get("shmem", 0)


def system_available_bytes() -> int:
    free: int | None = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            free = int(line.split()[1]) * 1024
            break
    if free is None:
        raise ValueError("no MemAvailable line in /proc/meminfo")
    if (folder := _cgroup_dir()) is not None and (hr := cgroup_headroom((folder / "memory.max").read_text().strip(), (folder / "memory.stat").read_text())) is not None:
        free = min(free, hr)
    return free


def cuda_free_bytes() -> int:
    return torch.cuda.mem_get_info()[0]


def discrete_gpu_probe() -> Callable[[], int] | None:
    return cuda_free_bytes if (torch.cuda.is_available() and not torch.cuda.get_device_properties(0).is_integrated) else None


class MemoryManager:
    def __init__(self, available_bytes: Callable[[], int] = system_available_bytes, log: Callable[[str], None] | None = None, gpu_available_bytes: Callable[[], int] | None = None) -> None:
        self._available, self._gpu_available = available_bytes, gpu_available_bytes
        self._log: Callable[[str], None] = log if log is not None else _print
        self._lock: threading.RLock = threading.RLock()
        self._models: dict[str, Swappable] = {}
        self._resident: dict[str, bool] = {}

    def register(self, name: str, model: Swappable) -> None:
        with self._lock:
            self._models[name], self._resident[name] = model, True

    @contextmanager
    def released(self, *names: str) -> Generator[None]:
        with self._lock:
            taken: list[str] = []
            try:
                for n in names:
                    if self._resident[n]:
                        t0 = time.perf_counter()
                        # Marked before the release: one that fails midway has already moved some weights, and
                        # the restore below has to bring them back.
                        self._resident[n] = False
                        taken.append(n)
                        self._models[n].release()
                        self._report("released", n, t0)
                yield
            finally:
                # The block's own garbage (a failed caption's frames hold GPU tensors) goes before the restore.
                empty_cache()
                for n in taken:
                    t0 = time.perf_counter()
                    self._models[n].restore()
                    self._resident[n] = True
                    self._report("restored", n, t0)

    def _report(self, what: str, name: str, started: float) -> None:
        self._log(f"memory: {what} {name} in {time.perf_counter() - started:.1f} s (MemAvailable {self._available() / GIB:.1f} GiB)")

    @contextmanager
    def resident(self, *names: str) -> Generator[None]:
        with self._lock:
            for name in names:
                if not self._resident[name]:
                    t0: float = time.perf_counter()
                    self._models[name].restore()
                    self._resident[name] = True
                    self._report("restored", name, t0)
            yield

    def require(self, nbytes: int, what: str, on: Literal["host", "gpu"] = "host") -> None:
        probe = self._gpu_available if on == "gpu" else None
        free: int = probe() if probe is not None else self._available()
        if free < nbytes:
            raise MemoryError(f"{what} needs {nbytes / GIB:.1f} GiB of {'GPU memory' if probe else 'host memory'} but only {free / GIB:.1f} GiB are available")


def _print(line: str) -> None:
    print(line, flush=True)


def empty_cache(*, collect: bool = True) -> None:
    if collect:
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ModuleSwap:
    def __init__(self, module: torch.nn.Module, snapshot: Path, device: str = "cuda", max_shard_bytes: int = 4 * GIB) -> None:
        self.module, self.snapshot, self.device, self.max_shard_bytes = module, snapshot, device, max_shard_bytes

    def _shards(self) -> list[Path]:
        return sorted(self.snapshot.glob("part-*.safetensors"))

    def _write_snapshot(self, state: dict[str, torch.Tensor]) -> None:
        self.snapshot.mkdir(parents=True, exist_ok=True)
        for stale in self.snapshot.iterdir():
            stale.unlink()
        shard, size, index = {}, 0, 0
        for key, tensor in state.items():
            nb: int = tensor.nbytes
            if shard and size + nb > self.max_shard_bytes:
                save_file(shard, str(self.snapshot / f"part-{index:05d}.safetensors"))
                shard, size, index = {}, 0, index + 1
            shard[key] = tensor.detach().contiguous()
            size += nb
        if shard:
            save_file(shard, str(self.snapshot / f"part-{index:05d}.safetensors"))
        (self.snapshot / COMPLETE).write_text(f"{len(state)} tensors\n")

    def release(self) -> None:
        state: dict[str, torch.Tensor] = self.module.state_dict()
        if not (self.snapshot / COMPLETE).exists():
            self._write_snapshot(state)
        meta: dict[str, torch.Tensor] = {k: torch.empty_like(t, device="meta") for k, t in state.items()}
        del state
        self.module.load_state_dict(meta, assign=True)
        empty_cache()

    def restore(self) -> None:
        for path in self._shards():
            self.module.load_state_dict(load_file(str(path), device=self.device), assign=True, strict=False)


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
        for owner, name, is_p, canonical in self.released:
            if canonical not in on_device:
                on_device[canonical] = self.to_device(self.host[canonical])
            point_slot(owner, name, is_p, on_device[canonical])
        self.released = []
        if any(t.is_cuda for t in on_device.values()):
            # Copies from pinned memory are asynchronous: wait, so the caller's timing and free-memory readings are true.
            torch.cuda.synchronize()
        if not self.keep_host_copy:
            self.host = {}
            gc.collect()


class PartialHostSwap:
    """Release `primary` first, and `overflow` (the rest) only when that leaves too little free GPU memory."""

    def __init__(self, primary: Swappable, overflow: Swappable, *, name: str, min_free_bytes: int, free_bytes: Callable[[], int] = cuda_free_bytes, log: Callable[[str], None] | None = None) -> None:
        self.primary, self.overflow, self.name, self.min_free_bytes, self.free_bytes = primary, overflow, name, min_free_bytes, free_bytes
        self._log: Callable[[str], None] = log if log is not None else _print
        self.used_overflow: bool = False

    def release(self) -> None:
        self.primary.release()
        free: int = self.free_bytes()
        if free < self.min_free_bytes:
            self._log(f"memory: partial {self.name} release left {free / GIB:.1f} GiB GPU free (< {self.min_free_bytes / GIB:.1f} GiB); releasing remaining {self.name}")
            # Set before the release: one that fails midway has already moved tensors that restore() must bring back.
            self.used_overflow = True
            self.overflow.release()

    def restore(self) -> None:
        if self.used_overflow:
            self.overflow.restore()
            self.used_overflow = False
        self.primary.restore()


def tensor_slots(m: torch.nn.Module) -> list[tuple[torch.nn.Module, str, bool]]:
    return [s for o in m.modules() for s in (*((o, n, True) for n, p in o._parameters.items() if p is not None), *((o, n, False) for n, b in o._buffers.items() if b is not None))]


def slot_tensor(o: torch.nn.Module, name: str, is_parameter: bool) -> torch.Tensor:
    tensor: torch.Tensor | None = o._parameters[name] if is_parameter else o._buffers[name]
    assert tensor is not None
    return tensor


def module_bytes(module: torch.nn.Module) -> int:
    return sum(t.nbytes for t in [*module.parameters(), *module.buffers()])


def pin_slots(layout: list[tuple[torch.nn.Module, str, bool]]) -> list[torch.Tensor]:
    """Move each slot's tensor to pinned host memory, repointing each slot in place."""
    pinned: list[torch.Tensor] = []
    for owner, name, is_p in layout:
        t: torch.Tensor = slot_tensor(owner, name, is_p).detach().to("cpu").pin_memory()
        point_slot(owner, name, is_p, t)
        pinned.append(t)
    return pinned


def point_slots(layout: list[tuple[torch.nn.Module, str, bool]], tensors: list[torch.Tensor]) -> None:
    for (o, n, is_p), data in zip(layout, tensors, strict=True):
        point_slot(o, n, is_p, data)


def point_slot(o: torch.nn.Module, name: str, is_parameter: bool, data: torch.Tensor) -> None:
    if is_parameter:
        param: torch.Tensor | None = o._parameters[name]
        assert param is not None
        param.data = data
    else:
        o._buffers[name] = data
