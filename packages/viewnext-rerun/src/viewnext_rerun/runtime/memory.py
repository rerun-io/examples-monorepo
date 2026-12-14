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
                        self._models[n].release()
                        self._resident[n] = False
                        taken.append(n)
                        empty_cache()
                        self._report("released", n, t0)
                yield
            finally:
                empty_cache()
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


def empty_cache() -> None:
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


class HostSwap:
    def __init__(self, module: torch.nn.Module, on_device: Callable[[torch.Tensor], bool] = lambda t: t.is_cuda, to_host: Callable[[torch.Tensor], torch.Tensor] = _host_copy, to_device: Callable[[torch.Tensor], torch.Tensor] | None = None, keep_host_copy: bool = False) -> None:
        self.module, self.on_device, self.to_host = module, on_device, to_host
        self.to_device: Callable[[torch.Tensor], torch.Tensor] = to_device if to_device is not None else (lambda t: t.to("cuda"))
        self.keep_host_copy: bool = keep_host_copy
        self.host: dict[tuple[int, str, bool], torch.Tensor] = {}
        self.released: list[tuple[torch.nn.Module, str, bool, tuple[int, str, bool]]] = []

    def release(self) -> None:
        for owner, name, is_p in tensor_slots(self.module):
            t: torch.Tensor = slot_tensor(owner, name, is_p)
            if not self.on_device(t):
                continue
            key: tuple[int, str, bool] = (id(owner), name, is_p)
            if key not in self.host:
                self.host[key] = self.to_host(t)
            point_slot(owner, name, is_p, self.host[key])
            self.released.append((owner, name, is_p, key))

    def restore(self) -> None:
        for owner, name, is_p, key in self.released:
            point_slot(owner, name, is_p, self.to_device(self.host[key]))
        self.released = []
        if not self.keep_host_copy:
            self.host = {}
            gc.collect()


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
