"""Swappable model memory management for unified and discrete GPUs."""

import ctypes
import threading
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import torch
from safetensors.torch import load_file, save_file
from trtkit.on_demand import clear_error_frames, empty_cache

from viewnext_rerun.watchdog import meminfo_kib

GIB: int = 2**30
COMPLETE: str = "COMPLETE"


@runtime_checkable
class Swappable(Protocol):
    def release(self) -> None: ...
    def restore(self) -> None: ...


@runtime_checkable
class Movable(Protocol):
    """A torch module or a monopriors predictor, as far as a visit to the GPU needs one."""

    def to(self, device: Literal["cuda", "cpu"]) -> object: ...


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
    free: int = meminfo_kib(Path("/proc/meminfo").read_text(), "MemAvailable") * 1024
    if (folder := _cgroup_dir()) is None:
        return free
    headroom: int | None = cgroup_headroom((folder / "memory.max").read_text().strip(), (folder / "memory.stat").read_text())
    return free if headroom is None else min(free, headroom)


def cuda_free_bytes() -> int:
    return torch.cuda.mem_get_info()[0]


def give_back_freed_memory() -> None:
    """Return the heap memory that is free inside this process to the system.

    glibc keeps freed blocks that lie under one still in use. After a few models had moved to the GPU and back, that was
    4 GB, which count against the service's memory limit. It takes up to 0.3 s.
    """
    ctypes.CDLL(None).malloc_trim(0)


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

    @contextmanager
    def visiting(self, what: str, weights: Movable | None, nbytes: int, *, beside: str = "dit") -> Generator[None]:
        """Give the GPU to a model that borrows it, in the turn of `beside`; when the block ends, the GPU is as it was.

        `beside` leaves the GPU for that time only when the visitor does not fit next to it. Whatever fails, the memory
        of the failed run is free again before `beside` comes back.

        Args:
            what: The visitor's name, for the error.
            weights: Host-parked weights to move in and out, or None for a model that stays on the GPU.
            nbytes: Free GPU memory that the visit needs, weights included. Not used for a model that stays.
            beside: The registered model whose turn the visit takes.

        Raises:
            MemoryError: When the visitor does not fit, even without `beside`. Its weights have not moved then.
        """
        with self.resident(beside):
            fits: bool = weights is None or self.fits_on_gpu(nbytes)
            with nullcontext() if fits else self.released(beside):
                if not fits:
                    self.require(nbytes, what, on="gpu")
                try:
                    if weights is not None:
                        # Inside the try: a move that runs out of memory halfway has already put some weights on the GPU.
                        weights.to("cuda")
                    yield
                except Exception as error:
                    # The error's frames hold the tensors of the failed run, and `beside` needs that memory before the error is handled.
                    clear_error_frames(error)
                    raise
                finally:
                    if weights is not None:
                        weights.to("cpu")
                        give_back_freed_memory()
                    empty_cache(collect=False)

    def fits_on_gpu(self, nbytes: int) -> bool:
        """Whether `nbytes` are free on a discrete GPU, once PyTorch gives back what it only caches."""
        if self._gpu_available is None:
            return True
        empty_cache(collect=False)
        return self._gpu_available() >= nbytes

    def require(self, nbytes: int, what: str, on: Literal["host", "gpu"] = "host") -> None:
        probe = self._gpu_available if on == "gpu" else None
        free: int = probe() if probe is not None else self._available()
        if free < nbytes:
            raise MemoryError(f"{what} needs {nbytes / GIB:.1f} GiB of {'GPU memory' if probe else 'host memory'} but only {free / GIB:.1f} GiB are available")


def _print(line: str) -> None:
    print(line, flush=True)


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


def module_bytes(module: torch.nn.Module) -> int:
    return sum(t.nbytes for t in [*module.parameters(), *module.buffers()])
