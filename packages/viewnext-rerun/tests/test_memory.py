"""The memory manager: the DiT leaves unified memory while the caption models run, and comes back for renders."""

import threading
import time
from pathlib import Path

import pytest
import torch

from viewnext_rerun.runtime.memory import MemoryManager, ModuleSwap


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


def test_host_swap_moves_only_the_gpu_tensors_out_and_back() -> None:
    from viewnext_rerun.runtime.memory import HostSwap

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
    from viewnext_rerun.runtime.memory import HostSwap

    module = torch.nn.Linear(4, 4)
    moved: list[str] = []
    swap = HostSwap(module, on_device=lambda t: True, to_host=lambda t: moved.append("host") or t.clone(), to_device=lambda t: t.clone())
    swap.release()
    swap.restore()
    assert swap.host == {}
    swap.release()
    assert moved == ["host"] * 4   # weight + bias, twice


def test_cgroup_headroom_counts_pinned_shmem_as_used() -> None:
    from viewnext_rerun.runtime.memory import cgroup_headroom

    gib: int = 2**30
    stat: str = f"anon {11 * gib}\nfile {37 * gib}\nshmem {37 * gib}\n"   # the 5090 app: pinned blocks are shmem
    assert cgroup_headroom(str(130 * gib), stat) == 82 * gib
    assert cgroup_headroom("max", stat) is None


def test_host_swap_deduplicates_tied_weights_and_preserves_tying() -> None:
    from viewnext_rerun.runtime.memory import HostSwap

    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Linear(4, 4, bias=False)
            self.head = torch.nn.Linear(4, 4, bias=False)
            self.head.weight = self.emb.weight

    module = Tied()
    host_copies: int = 0
    device_copies: int = 0

    def to_host(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal host_copies
        host_copies += 1
        return tensor.detach().clone()

    def to_device(tensor: torch.Tensor) -> torch.Tensor:
        nonlocal device_copies
        device_copies += 1
        return tensor.detach().clone()

    swap = HostSwap(module, on_device=lambda _t: True, to_host=to_host, to_device=to_device, keep_host_copy=True)
    expected = module.emb.weight.detach().clone()
    swap.release()
    assert host_copies == 1
    assert module.emb.weight.data_ptr() == module.head.weight.data_ptr()
    swap.restore()
    assert device_copies == 1
    assert module.emb.weight.data_ptr() == module.head.weight.data_ptr()
    torch.testing.assert_close(module.head.weight.detach(), expected)
    swap.release()
    swap.restore()
    assert host_copies == 1 and device_copies == 2
    assert module.emb.weight.data_ptr() == module.head.weight.data_ptr()


def test_host_swap_skips_excluded_owners() -> None:
    from viewnext_rerun.runtime.memory import HostSwap

    module = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), torch.nn.Linear(4, 4, bias=False))
    moved: list[int] = []
    excluded = {id(module[1])}
    m1: torch.nn.Linear = module[1]  # type: ignore[assignment]
    orig_ptr = m1.weight.data_ptr()
    swap = HostSwap(
        module,
        on_device=lambda _t: True,
        to_host=lambda t: (moved.append(t.numel()), t.detach().clone())[1],
        to_device=lambda t: t.detach().clone(),
        keep_host_copy=True,
        exclude_owners=excluded,
    )
    swap.release()
    assert moved == [16]
    assert m1.weight.data_ptr() == orig_ptr
    swap.restore()
    assert m1.weight.data_ptr() == orig_ptr


def test_select_release_modules_picks_fewest_resident_blocks_covering_target() -> None:
    from viewnext_rerun.runtime.memory import select_release_modules

    class FakeDiT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # 4 blocks of 16 float32 = 64 bytes each; treat first 3 as "resident" and last 1 as "streamed".
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False) for _ in range(4)])
            self.head = torch.nn.Linear(4, 4, bias=False)

    dit = FakeDiT()
    resident_ptrs = {b.weight.data_ptr() for b in list(dit.blocks)[:3]}  # type: ignore[union-attr]
    subset = select_release_modules(dit, target_bytes=128, on_device=lambda t: t.data_ptr() in resident_ptrs)
    assert isinstance(subset, torch.nn.ModuleList)
    assert list(subset) == [dit.blocks[2], dit.blocks[1]]
    # If target exceeds resident blocks, fall back to releasing the full module.
    full = select_release_modules(dit, target_bytes=256, on_device=lambda t: t.data_ptr() in resident_ptrs)
    assert full is dit


def test_pack_pinned_tensors_preserves_values_and_avoids_pow2_bloat() -> None:
    from viewnext_rerun.runtime.memory import pack_pinned_tensors

    # Three 300 KiB tensors (900 KiB total): individual pow2 rounding would allocate 3 * 512 = 1536 KiB;
    # packed into one slab they fit in a single 1024 KiB slab.
    torch.manual_seed(0)
    tensors = [torch.randn(300 * 512, dtype=torch.bfloat16) for _ in range(3)]
    views, slabs = pack_pinned_tensors(tensors, pin=False)
    assert len(views) == 3
    for orig, view in zip(tensors, views, strict=True):
        assert view.shape == orig.shape and view.dtype == orig.dtype
        assert torch.equal(view, orig)
    logical = sum(t.numel() * t.element_size() for t in tensors)
    allocated = sum(s.numel() * s.element_size() for s in slabs)
    assert allocated < 1.2 * logical


def test_partial_host_swap_uses_primary_when_vram_fits_and_overflows_when_tight() -> None:
    from viewnext_rerun.runtime.memory import HostSwap, PartialHostSwap

    class FakeDiT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False) for _ in range(3)])
            self.head = torch.nn.Linear(4, 4, bias=False)

    dit = FakeDiT()
    before = {k: v.clone() for k, v in dit.state_dict().items()}
    on_dev: set[int] = {p.data_ptr() for p in dit.parameters()}

    def move_to_host(t: torch.Tensor) -> torch.Tensor:
        on_dev.discard(t.data_ptr())
        return t.detach().clone()

    def move_to_dev(t: torch.Tensor) -> torch.Tensor:
        out = t.detach().clone()
        on_dev.add(out.data_ptr())
        return out

    primary_mod = torch.nn.ModuleList([dit.blocks[2], dit.blocks[1]])
    primary = HostSwap(primary_mod, on_device=lambda t: t.data_ptr() in on_dev, to_host=move_to_host, to_device=move_to_dev, keep_host_copy=True)
    overflow = HostSwap(dit, on_device=lambda t: t.data_ptr() in on_dev, to_host=move_to_host, to_device=move_to_dev, keep_host_copy=False)

    # Case 1: plenty of free GPU memory -> only primary releases; blocks[0] and head stay on device.
    free_now: list[int] = [20 * 2**30]
    logs: list[str] = []
    swap = PartialHostSwap(primary, overflow, min_free_bytes=11 * 2**30, free_bytes=lambda: free_now[0], log=logs.append)
    swap.release()
    assert len(primary.released) == 2 and len(overflow.released) == 0
    assert dit.blocks[0].weight.data_ptr() in on_dev and dit.head.weight.data_ptr() in on_dev  # type: ignore[union-attr]
    assert logs == []
    swap.restore()
    assert all(torch.equal(before[k], v) for k, v in dit.state_dict().items())

    # Case 2: tight GPU memory -> primary releases first, probe fails check, overflow releases the rest too.
    free_now[0] = 8 * 2**30
    swap.release()
    assert len(primary.released) == 2 and len(overflow.released) == 2
    assert all(p.data_ptr() not in on_dev for p in dit.parameters())
    assert len(logs) == 1 and "releasing remaining dit" in logs[0]
    swap.restore()
    assert len(overflow.released) == 0 and len(overflow.host) == 0
    assert all(torch.equal(before[k], v) for k, v in dit.state_dict().items())
