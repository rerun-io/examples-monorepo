"""The memory manager: the DiT leaves unified memory while the caption models run, and comes back for renders."""

import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from trtkit.on_demand import HostSwap

from viewnext_rerun.runtime.memory import (
    GIB,
    MemoryManager,
    ModuleSwap,
    PartialHostSwap,
    cgroup_headroom,
)


class Recorder:
    """A swappable model that writes what happens to it into a shared log."""

    def __init__(self, name: str, log: list[str]) -> None:
        self.name, self.log = name, log

    def release(self) -> None:
        self.log.append(f"release {self.name}")

    def restore(self) -> None:
        self.log.append(f"restore {self.name}")


def test_released_frees_the_model_for_the_block_and_brings_it_back() -> None:
    log: list[str] = []
    manager = MemoryManager()
    manager.register("dit", Recorder("dit", log))
    with manager.released("dit"):
        log.append("caption")
    assert log == ["release dit", "caption", "restore dit"]


def test_release_and_restore_are_logged_with_the_memory_available() -> None:
    lines: list[str] = []
    manager = MemoryManager(available_bytes=lambda: 40 * 2**30, log=lines.append)
    manager.register("dit", Recorder("dit", []))
    with manager.released("dit"):
        pass
    assert [line.split(" in ")[0] for line in lines] == ["memory: released dit", "memory: restored dit"]
    assert all("MemAvailable 40.0 GiB" in line for line in lines)


def test_released_brings_the_model_back_when_the_block_fails() -> None:
    log: list[str] = []
    manager = MemoryManager()
    manager.register("dit", Recorder("dit", log))
    with pytest.raises(RuntimeError), manager.released("dit"):
        raise RuntimeError("caption failed")
    assert log == ["release dit", "restore dit"]


def test_a_render_waits_until_the_caption_block_has_restored_the_model() -> None:
    log: list[str] = []
    manager = MemoryManager()
    manager.register("dit", Recorder("dit", log))
    inside = threading.Event()

    def caption() -> None:
        with manager.released("dit"):
            inside.set()
            time.sleep(0.2)
            log.append("caption done")

    worker = threading.Thread(target=caption)
    worker.start()
    inside.wait()
    with manager.resident("dit"):
        log.append("render")
    worker.join()
    assert log == ["release dit", "caption done", "restore dit", "render"]


def test_require_refuses_a_load_that_does_not_fit() -> None:
    manager = MemoryManager(available_bytes=lambda: 10 * 2**30)
    manager.require(8 * 2**30, "Gemma 4")
    with pytest.raises(MemoryError, match="H3 text encoder"):
        manager.require(64 * 2**30, "H3 text encoder")


class Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Linear(16, 32)
        self.b = torch.nn.Linear(32, 4, bias=False)
        self.register_buffer("table", torch.arange(5.0))
        self.register_buffer("freqs", torch.linspace(0, 1, 7), persistent=False)


def test_module_swap_frees_the_weights_and_restores_them_exactly(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = Tiny().requires_grad_(False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    swap = ModuleSwap(model, tmp_path / "snapshot", device="cpu", max_shard_bytes=600)
    swap.release()
    assert all(p.is_meta for p in model.parameters())
    swap.restore()
    after = model.state_dict()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert torch.equal(model.freqs, torch.linspace(0, 1, 7))
    assert not any(p.requires_grad for p in model.parameters())
    assert len(list((tmp_path / "snapshot").glob("*.safetensors"))) > 1


def test_module_swap_writes_its_snapshot_once(tmp_path: Path) -> None:
    model = Tiny()
    swap = ModuleSwap(model, tmp_path / "snapshot", device="cpu")
    swap.release()
    swap.restore()
    written = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "snapshot").iterdir()}
    swap.release()
    swap.restore()
    assert {p.name: p.stat().st_mtime_ns for p in (tmp_path / "snapshot").iterdir()} == written


def test_on_a_discrete_gpu_a_gpu_load_is_checked_against_free_gpu_memory() -> None:
    manager = MemoryManager(available_bytes=lambda: 100 * 2**30, gpu_available_bytes=lambda: 10 * 2**30)
    manager.require(8 * 2**30, "Gemma 4", on="gpu")
    with pytest.raises(MemoryError, match=r"Gemma 4 needs 16\.0 GiB of GPU memory but only 10\.0 GiB"):
        manager.require(16 * 2**30, "Gemma 4", on="gpu")
    manager.require(16 * 2**30, "a host load")  # the host side still has 100 GiB


def test_with_unified_memory_a_gpu_load_is_checked_against_host_memory() -> None:
    manager = MemoryManager(available_bytes=lambda: 10 * 2**30)
    with pytest.raises(MemoryError, match="host memory"):
        manager.require(16 * 2**30, "Gemma 4", on="gpu")


def test_cgroup_headroom_counts_pinned_shmem_as_used() -> None:
    gib: int = 2**30
    stat: str = f"anon {11 * gib}\nfile {37 * gib}\nshmem {37 * gib}\n"   # the 5090 app: pinned blocks are shmem
    assert cgroup_headroom(str(130 * gib), stat) == 82 * gib
    assert cgroup_headroom("max", stat) is None


class FakeDiT(torch.nn.Module):
    def __init__(self, num_blocks: int = 4) -> None:
        super().__init__()
        self.block_layers: list[torch.nn.Linear] = [torch.nn.Linear(4, 4, bias=False) for _ in range(num_blocks)]
        self.blocks = torch.nn.ModuleList(self.block_layers)
        self.head = torch.nn.Linear(4, 4, bias=False)


def _clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone()


def _partial_swap(dit: FakeDiT, free_bytes: Callable[[], int], overflow_to_host: Callable[[torch.Tensor], torch.Tensor] = _clone, log: Callable[[str], None] = lambda _s: None) -> tuple[PartialHostSwap, Callable[[torch.Tensor], bool]]:
    swaps: list[HostSwap] = []

    def on_device(t: torch.Tensor) -> bool:
        # Live host copies define "off the device": a freed address that malloc reuses must not count.
        return t.data_ptr() not in {h.data_ptr() for s in swaps for h in s.host.values()}

    primary = HostSwap(torch.nn.ModuleList([dit.blocks[2], dit.blocks[1]]), on_device=on_device, to_host=_clone, to_device=_clone, keep_host_copy=True)
    overflow = HostSwap(dit, on_device=on_device, to_host=overflow_to_host, to_device=_clone)
    swaps.extend((primary, overflow))
    return PartialHostSwap(primary, overflow, name="dit", min_free_bytes=11 * GIB, free_bytes=free_bytes, log=log), on_device


def test_partial_host_swap_releases_the_rest_only_when_gpu_memory_stays_tight() -> None:
    dit = FakeDiT(num_blocks=3)
    before = {k: v.clone() for k, v in dit.state_dict().items()}
    free: list[int] = [20 * GIB]
    logs: list[str] = []
    swap, on_device = _partial_swap(dit, lambda: free[0], log=logs.append)

    swap.release()
    assert [on_device(layer.weight) for layer in dit.block_layers] == [True, False, False] and on_device(dit.head.weight)
    assert logs == []
    swap.restore()
    assert all(on_device(p) for p in dit.parameters())

    free[0] = 8 * GIB
    swap.release()
    assert not any(on_device(p) for p in dit.parameters())
    assert len(logs) == 1 and "releasing remaining dit" in logs[0]
    swap.restore()
    assert all(on_device(p) for p in dit.parameters())
    assert all(torch.equal(before[k], v) for k, v in dit.state_dict().items())


def _host_copy_that_runs_out_after(count: int) -> Callable[[torch.Tensor], torch.Tensor]:
    made: list[torch.Tensor] = []

    def copy(t: torch.Tensor) -> torch.Tensor:
        if len(made) == count:
            raise MemoryError("host is full")
        made.append(_clone(t))
        return made[-1]

    return copy


def test_partial_host_swap_restores_everything_after_the_overflow_release_fails() -> None:
    dit = FakeDiT(num_blocks=3)
    before = {k: v.clone() for k, v in dit.state_dict().items()}
    swap, on_device = _partial_swap(dit, lambda: 8 * GIB, overflow_to_host=_host_copy_that_runs_out_after(1))

    with pytest.raises(MemoryError):
        swap.release()
    swap.restore()

    assert all(on_device(p) for p in dit.parameters())
    assert all(torch.equal(before[k], v) for k, v in dit.state_dict().items())


def test_released_brings_back_a_model_whose_release_failed_midway() -> None:
    dit = FakeDiT(num_blocks=3)
    before = {k: v.clone() for k, v in dit.state_dict().items()}
    swap, on_device = _partial_swap(dit, lambda: 8 * GIB, overflow_to_host=_host_copy_that_runs_out_after(1))
    manager = MemoryManager(available_bytes=lambda: 64 * GIB, log=lambda _s: None)
    manager.register("dit", swap)

    with pytest.raises(MemoryError), manager.released("dit"):
        pytest.fail("the block must not run after a failed release")

    assert all(on_device(p) for p in dit.parameters())
    assert all(torch.equal(before[k], v) for k, v in dit.state_dict().items())
    with manager.resident("dit"):
        assert all(on_device(p) for p in dit.parameters())


FREED_HEAP: str = """
import re
from pathlib import Path
from viewnext_rerun.runtime.memory import MemoryManager

class Weights:
    def to(self, device):
        if device == "cpu":  # the heap of small arrays is free, but its last one keeps glibc from giving it back
            blocks = [bytearray(b"x") * 60_000 for _ in range(4_000)]
            self.last = blocks[-1]

class Dit:
    def release(self): ...
    def restore(self): ...

def anon_mib():
    return int(re.search(r"RssAnon:\\s+(\\d+)", Path("/proc/self/status").read_text())[1]) // 1024

manager = MemoryManager(gpu_available_bytes=lambda: 2**40)
manager.register("dit", Dit())
before = anon_mib()
weights = Weights()
with manager.visiting("a model", weights, 1):
    pass
print(anon_mib() - before)
"""


def test_a_model_that_parks_gives_the_freed_host_memory_back() -> None:
    grown: str = subprocess.run([sys.executable, "-c", FREED_HEAP], check=True, capture_output=True, text=True).stdout
    assert int(grown.splitlines()[-1]) < 60  # of the 230 MiB that were freed
