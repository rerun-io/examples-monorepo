"""Models that wait in host memory: the guard for `with` blocks and the swap below it."""

import gc
import weakref

import pytest
import torch

from trtkit import on_demand
from trtkit.on_demand import HostSwap, OnDemandGpu


def _clone(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().clone()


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
    monkeypatch.setattr(on_demand.gc, "collect", lambda: collects.append(1) or 0)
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


def test_on_demand_gpu_is_reentrant_and_runs_offload_callback() -> None:
    module = torch.nn.Linear(8, 8)
    expected = module.weight.detach().clone()
    restores: list[int] = []
    offload_callbacks: list[int] = []

    def to_device(t: torch.Tensor) -> torch.Tensor:
        restores.append(1)
        return t.clone()

    def on_offload() -> None:
        offload_callbacks.append(1)

    guard = OnDemandGpu(
        module,
        to_device=to_device,
        on_offload=on_offload,
    )
    assert len(offload_callbacks) == 1
    with guard.on_gpu():
        assert len(restores) == 2  # weight + bias once
        with guard.on_gpu():
            assert len(restores) == 2  # reentrant: no second restore
        assert len(offload_callbacks) == 1  # inner exit does not offload
    assert len(offload_callbacks) == 2
    assert torch.equal(module.weight.detach(), expected)


def test_on_demand_gpu_offloads_even_when_body_raises() -> None:
    module = torch.nn.Linear(4, 4, bias=False)
    offloads: list[int] = []
    guard = OnDemandGpu(module, to_device=lambda t: t.clone(), on_offload=lambda: offloads.append(1))
    assert len(offloads) == 1
    with pytest.raises(RuntimeError, match="boom"), guard.on_gpu():
        raise RuntimeError("boom")
    assert len(offloads) == 2


def test_on_demand_gpu_rolls_back_partial_restore_and_recovers() -> None:
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False),
        torch.nn.Linear(4, 4, bias=False),
    )
    fail: list[bool] = [True]
    device_ptrs: set[int] = set()
    offloads: list[int] = []

    def to_device(t: torch.Tensor) -> torch.Tensor:
        if fail[0] and len(device_ptrs) == 1:
            raise RuntimeError("CUDA out of memory")
        copy: torch.Tensor = t.detach().clone()
        device_ptrs.add(copy.data_ptr())
        return copy

    guard = OnDemandGpu(module, to_device=to_device, on_offload=lambda: offloads.append(1))
    host_ptrs: set[int] = {p.data_ptr() for p in module.parameters()}
    assert len(offloads) == 1

    with pytest.raises(RuntimeError, match="out of memory"), guard.on_gpu():
        pytest.fail("body must not run when restore fails")

    assert {p.data_ptr() for p in module.parameters()} == host_ptrs
    assert len(offloads) == 2

    fail[0] = False
    with guard.on_gpu():
        assert all(p.data_ptr() in device_ptrs for p in module.parameters())
    assert {p.data_ptr() for p in module.parameters()} == host_ptrs
    assert len(offloads) == 3


def test_an_error_that_leaves_the_block_gives_up_the_tensors_of_its_frames() -> None:
    """A caller that keeps the error (Gradio does) must not keep a failed run's tensors on the GPU."""
    guard = OnDemandGpu(torch.nn.Linear(4, 4), to_device=_clone)
    held: list[weakref.ref[torch.Tensor]] = []

    def run() -> None:
        latents: torch.Tensor = torch.zeros(4)
        held.append(weakref.ref(latents))
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom") as failure, guard.on_gpu():
        run()
    assert failure.value.__traceback__ is not None and held[0]() is None


def test_modules_kept_out_of_the_guard_stay_where_they_are() -> None:
    table = torch.nn.Embedding(4, 4)
    module = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False), table)
    before: int = table.weight.data_ptr()
    guard = OnDemandGpu(module, to_device=_clone, exclude=(table,))
    with guard.on_gpu():
        assert table.weight.data_ptr() == before
    assert table.weight.data_ptr() == before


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
