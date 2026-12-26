"""The memory manager: the DiT leaves unified memory while the caption models run, and comes back for renders."""

import gc
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from viewnext_rerun.runtime import memory
from viewnext_rerun.runtime.memory import (
    GIB,
    HostSwap,
    MemoryManager,
    ModuleSwap,
    PackedBlockSlabs,
    PartialHostSwap,
    cgroup_headroom,
    pack_block_slabs,
    pack_pinned_tensors,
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


def test_restoring_host_tensors_does_not_start_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_cuda() -> None:
        raise AssertionError("a swap of CPU tensors must not touch the GPU")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", no_cuda)
    module = torch.nn.Linear(4, 4)
    swap = HostSwap(module, on_device=lambda t: True, to_host=lambda t: t.clone(), to_device=lambda t: t.clone(), keep_host_copy=True)
    swap.release()
    swap.restore()


def test_host_swap_moves_only_the_gpu_tensors_out_and_back() -> None:
    module = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 4))
    moved: list[str] = []

    def to_host(tensor: torch.Tensor) -> torch.Tensor:
        moved.append("host")
        return tensor.clone()

    swap = HostSwap(module, on_device=lambda t: t is module[0].weight or t is module[0].bias, to_host=to_host,
                    to_device=lambda t: t.clone(), keep_host_copy=True)
    m0: torch.nn.Linear = module[0]  # type: ignore[assignment]
    weight = m0.weight.detach().clone()
    swap.release()
    assert moved == ["host", "host"]   # the two "GPU" tensors; module[1] stays where it is
    swap.restore()
    torch.testing.assert_close(m0.weight.detach(), weight)
    swap.release()
    assert moved == ["host", "host"]   # the host copies are made once and reused


def test_host_swap_drops_its_host_copies_after_restore_unless_asked_to_keep_them() -> None:
    module = torch.nn.Linear(4, 4)
    moved: list[str] = []
    swap = HostSwap(module, on_device=lambda t: True, to_host=lambda t: moved.append("host") or t.clone(), to_device=lambda t: t.clone())
    swap.release()
    swap.restore()
    assert swap.host == {}
    swap.release()
    assert moved == ["host"] * 4   # weight + bias, twice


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


def test_host_swap_makes_one_host_copy_for_tied_weights_and_keeps_them_tied() -> None:
    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Linear(4, 4, bias=False)
            self.head = torch.nn.Linear(4, 4, bias=False)
            self.head.weight = self.emb.weight
            self.alias = torch.nn.Linear(4, 4, bias=False)
            self.alias.weight = torch.nn.Parameter(self.emb.weight.data)

    module = Tied()
    expected = module.emb.weight.detach().clone()
    host_copies: list[torch.Tensor] = []
    device_copies: list[torch.Tensor] = []
    swap = HostSwap(module, on_device=lambda _t: True, to_host=lambda t: (host_copies.append(_clone(t)), host_copies[-1])[1], to_device=lambda t: (device_copies.append(_clone(t)), device_copies[-1])[1], keep_host_copy=True)

    for cycle in (1, 2):
        swap.release()
        assert len(host_copies) == 1
        assert module.emb.weight is module.head.weight and module.alias.weight.data_ptr() == module.emb.weight.data_ptr() == host_copies[0].data_ptr()
        swap.restore()
        assert len(device_copies) == cycle
        assert module.alias.weight.data_ptr() == module.emb.weight.data_ptr() == device_copies[-1].data_ptr()
        torch.testing.assert_close(module.alias.weight.detach(), expected)


def test_host_swap_leaves_excluded_modules_and_their_children_alone() -> None:
    inner = torch.nn.Linear(4, 4, bias=False)
    kept_out = torch.nn.Sequential(inner)
    module = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), kept_out)
    untouched: int = inner.weight.data_ptr()
    moved: list[int] = []
    swap = HostSwap(module, on_device=lambda _t: True, to_host=lambda t: (moved.append(t.numel()), _clone(t))[1], to_device=_clone, keep_host_copy=True, exclude=(kept_out,))
    swap.release()
    assert moved == [16] and inner.weight.data_ptr() == untouched
    swap.restore()
    assert inner.weight.data_ptr() == untouched


def test_pack_pinned_tensors_keeps_order_values_and_dtypes_in_few_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "_SLAB_BYTES", 4096)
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


def test_a_packed_host_swap_restores_the_weights_exactly_and_keeps_its_views_alive() -> None:
    module = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 2))
    before = {k: v.clone() for k, v in module.state_dict().items()}
    swap = HostSwap(module, on_device=lambda _t: True, to_host=lambda _t: pytest.fail("a packed swap copies in one batch"), to_device=_clone, keep_host_copy=True, pack_pinned=True)
    for _ in range(2):
        swap.release()
        gc.collect()
        assert all(torch.equal(before[k], v) for k, v in module.state_dict().items())
        swap.restore()
        assert all(torch.equal(before[k], v) for k, v in module.state_dict().items())


def test_a_kept_host_swap_collects_garbage_only_when_it_makes_new_copies(monkeypatch: pytest.MonkeyPatch) -> None:
    collects: list[int] = []
    monkeypatch.setattr(memory.gc, "collect", lambda: collects.append(1) or 0)
    kept = HostSwap(torch.nn.Linear(4, 4), on_device=lambda _t: True, to_host=_clone, to_device=_clone, keep_host_copy=True)
    for expected in (1, 1, 1):
        kept.release()
        kept.restore()
        assert len(collects) == expected

    collects.clear()
    unkept = HostSwap(torch.nn.Linear(4, 4), on_device=lambda _t: True, to_host=_clone, to_device=_clone)
    unkept.release()
    unkept.restore()
    assert len(collects) == 2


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


def test_the_service_process_gets_no_transparent_huge_pages() -> None:
    """In a child process, because the setting stays for the life of a process."""
    code: str = "from viewnext_rerun.runtime.memory import disable_huge_pages; disable_huge_pages(); print(open('/proc/self/status').read())"
    status: str = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert re.search(r"^THP_enabled:\s+0$", status, re.MULTILINE)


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


def test_pack_block_slabs_packs_each_block_contiguously_in_shared_arenas(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "_BLOCK_ARENA_BYTES", 8192)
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


def test_host_swap_restore_rolls_back_moved_tensors_when_load_fails_midway() -> None:
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False),
        torch.nn.Linear(4, 4, bias=False),
        torch.nn.Linear(4, 4, bias=False),
    )
    expected = {k: v.detach().clone() for k, v in module.state_dict().items()}
    fail: list[bool] = [True]
    device_ptrs: set[int] = set()

    def to_device(t: torch.Tensor) -> torch.Tensor:
        if fail[0] and len(device_ptrs) == 2:
            raise RuntimeError("CUDA out of memory")
        copy: torch.Tensor = _clone(t)
        device_ptrs.add(copy.data_ptr())
        return copy

    swap = HostSwap(module, on_device=lambda _t: True, to_host=_clone, to_device=to_device, keep_host_copy=True)
    swap.release()
    host_ptrs: set[int] = {p.data_ptr() for p in module.parameters()}

    with pytest.raises(RuntimeError, match="out of memory"):
        swap.restore()

    # Every already-moved tensor must be repointed back to its host copy, and swap.released kept intact.
    assert {p.data_ptr() for p in module.parameters()} == host_ptrs
    assert len(swap.released) == 3

    fail[0] = False
    swap.restore()
    assert all(p.data_ptr() in device_ptrs for p in module.parameters())
    assert all(torch.equal(v, expected[k]) for k, v in module.state_dict().items())


@pytest.mark.integration
def test_host_swap_restore_oom_leaves_nothing_on_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    torch.cuda.empty_cache()
    spare: int = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()  # an earlier test can leave room in the cache, which the cap allows
    layer_count: int = 8 + spare // (64 * 2**20)
    layers = torch.nn.ModuleList([torch.nn.Linear(4096, 4096, bias=False, dtype=torch.float32) for _ in range(layer_count)])  # 64 MiB each
    swap = HostSwap(layers, on_device=lambda _t: True, to_device=lambda t: t.to("cuda", non_blocking=True), keep_host_copy=True, pack_pinned=True)
    swap.release()
    torch.cuda.empty_cache()
    before: int = torch.cuda.memory_allocated()
    total: int = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction((torch.cuda.memory_reserved() + 260 * 2**20) / total)
    try:
        with pytest.raises(torch.OutOfMemoryError):
            swap.restore()
        assert torch.cuda.memory_allocated() == before
        assert all(p.device.type == "cpu" for p in layers.parameters())
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)
    swap.restore()
    try:
        assert all(p.is_cuda for p in layers.parameters())
    finally:
        swap.release()
