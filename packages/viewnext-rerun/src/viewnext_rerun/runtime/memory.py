"""Swappable model memory management for unified and discrete GPUs."""

import gc
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import torch
from safetensors.torch import load_file, save_file

GIB: int = 2**30
COMPLETE: str = "COMPLETE"
_PIN_ALIGN: int = 256
_MAX_SLAB_BYTES: int = 512 * 1024 * 1024  # 512 MiB exact pow2 slabs avoid CachingHostAllocator pow2 rounding bloat


def _next_pow2(n: int) -> int:
    return 1 << (max(1, n) - 1).bit_length()


def process_rss_bytes() -> int:
    """Current resident set size (VmRSS) of this process from /proc/self/status."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def pack_pinned_tensors(tensors: list[torch.Tensor], *, pin: bool = True) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Pack tensors into exact power-of-2 pinned host slabs so PyTorch's CachingHostAllocator wastes <1%."""
    if not tensors:
        return [], []
    # Largest-first bin packing lets >512 MiB tensors (e.g. Gemma's 1.25 GiB embed_tokens) share their
    # 2 GiB slab tail with smaller tensors instead of wasting 768 MiB to pow2 rounding.
    indexed: list[tuple[int, int, torch.Tensor]] = [
        (i, t.numel() * t.element_size(), t) for i, t in enumerate(tensors) if t.numel() > 0
    ]
    indexed.sort(key=lambda item: item[1], reverse=True)

    bins: list[int] = []
    bin_caps: list[int] = []
    placements: list[tuple[int, int, int, torch.Tensor]] = []
    for orig_idx, nbytes, t in indexed:
        aligned: int = (nbytes + _PIN_ALIGN - 1) & ~(_PIN_ALIGN - 1)
        placed: int = -1
        for b_idx, used in enumerate(bins):
            if used + nbytes <= bin_caps[b_idx]:
                placed = b_idx
                break
        if placed == -1:
            cap: int = max(_MAX_SLAB_BYTES, _next_pow2(max(nbytes, _PIN_ALIGN)))
            placed = len(bins)
            bins.append(0)
            bin_caps.append(cap)
        offset: int = bins[placed]
        bins[placed] = offset + aligned
        placements.append((orig_idx, placed, offset, t))

    use_pin: bool = pin and torch.cuda.is_available()
    slabs: list[torch.Tensor] = [
        torch.empty(_next_pow2(max(used, 4096)), dtype=torch.uint8, pin_memory=use_pin)
        for used in bins
    ]
    views: list[torch.Tensor | None] = [
        torch.empty(t.shape, dtype=t.dtype) if t.numel() == 0 else None for t in tensors
    ]
    for orig_idx, b_idx, offset, t in placements:
        nbytes = t.numel() * t.element_size()
        view: torch.Tensor = slabs[b_idx][offset : offset + nbytes].view(t.dtype).view(t.shape)
        view.copy_(t.detach())
        views[orig_idx] = view
    return [v for v in views if v is not None], slabs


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
    meminfo: dict[str, int] = {k: int(r.split()[0]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() for k, _, r in [line.partition(":")]}
    free: int = meminfo["MemAvailable"]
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
    def released(self, *names: str) -> Iterator[None]:
        with self._lock:
            taken: list[str] = []
            try:
                for n in names:
                    if self._resident[n]:
                        t0 = time.perf_counter()
                        model: Swappable = self._models[n]
                        model.release()
                        self._resident[n] = False
                        taken.append(n)
                        empty_cache(collect=_needs_gc(model))
                        self._report("released", n, t0)
                yield
            finally:
                empty_cache(collect=any(_needs_gc(self._models[n]) for n in taken))
                for n in taken:
                    t0 = time.perf_counter()
                    self._models[n].restore()
                    self._resident[n] = True
                    self._report("restored", n, t0)

    def _report(self, what: str, name: str, started: float) -> None:
        self._log(f"memory: {what} {name} in {time.perf_counter() - started:.1f} s (MemAvailable {self._available() / GIB:.1f} GiB)")

    @contextmanager
    def resident(self, *names: str) -> Iterator[None]:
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


def _needs_gc(model: Swappable) -> bool:
    # Kept HostSwaps only reassign tensor.data so old GPU storage drops to refcount 0 without cycles;
    # skipping a full gen-2 gc.collect() saves ~0.3 s per swap boundary.
    if isinstance(model, HostSwap) and model.keep_host_copy:
        return False
    if isinstance(model, PartialHostSwap) and not model.used_overflow:
        return not model.primary.keep_host_copy
    return True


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
            nb: int = tensor.numel() * tensor.element_size()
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


def pinned_host_copy(tensor: torch.Tensor) -> torch.Tensor:
    cpu: torch.Tensor = tensor.detach().to("cpu")
    return cpu.pin_memory() if torch.cuda.is_available() else cpu


class HostSwap:
    def __init__(
        self,
        module: torch.nn.Module,
        on_device: Callable[[torch.Tensor], bool] = lambda t: t.is_cuda,
        to_host: Callable[[torch.Tensor], torch.Tensor] = _host_copy,
        to_device: Callable[[torch.Tensor], torch.Tensor] | None = None,
        keep_host_copy: bool = False,
        exclude_owners: set[int] | None = None,
        sync_on_restore: bool = False,
        pack_pinned: bool = False,
    ) -> None:
        self.module, self.on_device, self.to_host = module, on_device, to_host
        self.to_device: Callable[[torch.Tensor], torch.Tensor] = to_device if to_device is not None else (lambda t: t.to("cuda"))
        self.keep_host_copy: bool = keep_host_copy
        self.exclude_owners: set[int] = set(exclude_owners) if exclude_owners is not None else set()
        self.sync_on_restore: bool = sync_on_restore
        self.pack_pinned: bool = pack_pinned
        self.host: dict[tuple[int, str, bool], torch.Tensor] = {}
        self._slabs: list[torch.Tensor] = []
        self._alias: dict[tuple[int, str, bool], tuple[int, str, bool]] = {}
        self.released: list[tuple[torch.nn.Module, str, bool, tuple[int, str, bool]]] = []

    def host_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.host.values())

    def slab_bytes(self) -> int:
        return sum(s.numel() * s.element_size() for s in self._slabs) if self._slabs else self.host_bytes()

    def release(self) -> None:
        # Inspect all slots before mutating any param.data: when two modules share the same Parameter object
        # (e.g. Gemma lm_head and embed_tokens), mutating the first changes the second's data_ptr immediately.
        pending: list[tuple[torch.nn.Module, str, bool, tuple[int, str, bool], torch.Tensor]] = []
        seen: dict[tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype], tuple[int, str, bool]] = {}
        missing_keys: list[tuple[int, str, bool]] = []
        missing_tensors: list[torch.Tensor] = []
        missing_seen: set[tuple[int, str, bool]] = set()
        for owner, name, is_p in tensor_slots(self.module):
            if id(owner) in self.exclude_owners:
                continue
            t: torch.Tensor = slot_tensor(owner, name, is_p)
            if not self.on_device(t):
                continue
            key: tuple[int, str, bool] = (id(owner), name, is_p)
            canonical: tuple[int, str, bool] | None = self._alias.get(key)
            if canonical is None:
                sig: tuple[int, tuple[int, ...], tuple[int, ...], torch.dtype] = (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype)
                canonical = seen.setdefault(sig, key)
                self._alias[key] = canonical
            if canonical not in self.host and canonical not in missing_seen:
                missing_seen.add(canonical)
                missing_keys.append(canonical)
                missing_tensors.append(t)
            pending.append((owner, name, is_p, canonical, t))
        packed_now: bool = False
        if missing_keys and self.pack_pinned:
            views, slabs = pack_pinned_tensors(missing_tensors, pin=True)
            for canonical, view in zip(missing_keys, views, strict=True):
                self.host[canonical] = view
            self._slabs.extend(slabs)
            packed_now = True
        for owner, name, is_p, canonical, t in pending:
            if canonical not in self.host:
                self.host[canonical] = self.to_host(t)
            point_slot(owner, name, is_p, self.host[canonical])
            self.released.append((owner, name, is_p, canonical))
        del pending, missing_tensors
        if packed_now:
            # Drop the source tensors (e.g. pageable from_pretrained weights) once packed into pinned slabs.
            gc.collect()

    def restore(self) -> None:
        restored: dict[tuple[int, str, bool], torch.Tensor] = {}
        for owner, name, is_p, canonical in self.released:
            if canonical not in restored:
                restored[canonical] = self.to_device(self.host[canonical])
            point_slot(owner, name, is_p, restored[canonical])
        self.released = []
        if self.sync_on_restore and torch.cuda.is_available():
            torch.cuda.synchronize()
        if not self.keep_host_copy:
            self.host = {}
            self._slabs = []
            self._alias = {}
            gc.collect()


class PartialHostSwap:
    """Release a pinned partial subset first; fall back to releasing the rest of the module if VRAM is tight."""

    def __init__(
        self,
        primary: HostSwap,
        overflow: HostSwap,
        *,
        min_free_bytes: int,
        free_bytes: Callable[[], int] = cuda_free_bytes,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.primary: HostSwap = primary
        self.overflow: HostSwap = overflow
        self.min_free_bytes: int = min_free_bytes
        self.free_bytes: Callable[[], int] = free_bytes
        self._log: Callable[[str], None] = log if log is not None else _print
        self.used_overflow: bool = False

    def host_bytes(self) -> int:
        return self.primary.host_bytes() + self.overflow.host_bytes()

    def slab_bytes(self) -> int:
        return self.primary.slab_bytes() + self.overflow.slab_bytes()

    def release(self) -> None:
        self.used_overflow = False
        self.primary.release()
        empty_cache(collect=False)
        free: int = self.free_bytes()
        if free < self.min_free_bytes:
            self._log(
                f"memory: partial dit release left {free / GIB:.1f} GiB GPU free (< {self.min_free_bytes / GIB:.1f} GiB); releasing remaining dit"
            )
            self.overflow.release()
            empty_cache(collect=True)
            self.used_overflow = True

    def restore(self) -> None:
        if self.used_overflow:
            self.overflow.restore()
            self.used_overflow = False
        self.primary.restore()


def select_release_modules(
    dit: torch.nn.Module,
    target_bytes: int,
    on_device: Callable[[torch.Tensor], bool] = lambda t: t.is_cuda,
) -> torch.nn.Module:
    """Select the fewest resident DiT blocks whose device tensors cover `target_bytes`, or fall back to `dit`."""
    blocks = getattr(dit, "blocks", None)
    if not isinstance(blocks, torch.nn.ModuleList):
        return dit
    chosen: list[torch.nn.Module] = []
    acc: int = 0
    for block in reversed(blocks):
        block_bytes: int = sum(
            slot_tensor(o, n, p).numel() * slot_tensor(o, n, p).element_size()
            for o, n, p in tensor_slots(block)
            if on_device(slot_tensor(o, n, p))
        )
        if block_bytes == 0:
            continue
        chosen.append(block)
        acc += block_bytes
        if acc >= target_bytes:
            return torch.nn.ModuleList(chosen)
    return dit


def tensor_slots(m: torch.nn.Module) -> list[tuple[torch.nn.Module, str, bool]]:
    return [s for o in m.modules() for s in (*((o, n, True) for n, p in o._parameters.items() if p is not None), *((o, n, False) for n, b in o._buffers.items() if b is not None))]


def slot_tensor(o: torch.nn.Module, name: str, is_parameter: bool) -> torch.Tensor:
    tensor: torch.Tensor | None = o._parameters[name] if is_parameter else o._buffers[name]
    assert tensor is not None
    return tensor


def module_bytes(module: torch.nn.Module) -> int:
    return sum(t.numel() * t.element_size() for t in [*module.parameters(), *module.buffers()])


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
