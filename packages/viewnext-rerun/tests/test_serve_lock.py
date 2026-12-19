"""The RTX 5090 wrappers in serve.py: a MapAnything lift runs under the memory lock, like renders and encodes."""

import threading
import time

import pytest
from torch import nn

from viewnext_rerun.apis.serve import gpu_entry, holding, on_gpu_while, vae_offloaded_on_error
from viewnext_rerun.runtime.memory import MemoryManager


class Recorder:
    """Fake swappable model recording release/restore events."""

    def __init__(self, log: list[str]) -> None:
        self.log = log

    def release(self) -> None:
        self.log.append("release")

    def restore(self) -> None:
        self.log.append("restore")


def _lock_taken_elsewhere(memory: MemoryManager) -> bool:
    got: list[bool] = []

    def probe() -> None:
        acquired: bool = memory._lock.acquire(timeout=0)
        if acquired:
            memory._lock.release()
        got.append(acquired)

    thread = threading.Thread(target=probe)
    thread.start()
    thread.join()
    return not got[0]


class FakeWeights:
    def __init__(self, log: list[str]) -> None:
        self.log = log

    def to(self, device: str) -> "FakeWeights":
        self.log.append(f"to {device}")
        return self


class FakeMultiView:
    def __init__(self, log: list[str], memory: MemoryManager) -> None:
        self.model = FakeWeights(log)
        self.log = log
        self.memory = memory

    def reconstruct(self) -> str:
        self.log.append(f"lift, lock held: {_lock_taken_elsewhere(self.memory)}")
        return "points"


def test_a_lift_moves_mapanything_in_and_out_under_the_memory_lock() -> None:
    log: list[str] = []
    memory = MemoryManager(available_bytes=lambda: 200 * 2**30)
    memory.register("dit", Recorder(log))
    view = FakeMultiView(log, memory)
    view.reconstruct = holding(memory, "dit", on_gpu_while(view.model, view.reconstruct))
    assert view.reconstruct() == "points"
    assert log == ["to cuda", "lift, lock held: True", "to cpu"]


class FakeVae:
    def __init__(self) -> None:
        self.offloaded = 0

    def offload(self) -> None:
        self.offloaded += 1


class FakeNvs:
    def __init__(self) -> None:
        self.placement = type("Placement", (), {"vae": FakeVae()})()


def test_a_failed_render_puts_the_vae_back_in_host_memory_and_still_raises() -> None:
    nvs = FakeNvs()

    def render() -> None:
        raise RuntimeError("CUDA out of memory")

    with pytest.raises(RuntimeError, match="out of memory"):
        vae_offloaded_on_error(nvs, render)()
    assert nvs.placement.vae.offloaded == 1
    assert vae_offloaded_on_error(nvs, lambda: "views")() == "views" and nvs.placement.vae.offloaded == 1


class FakeDit(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.condition_proj, self.token_refiner, self.rope = nn.Identity(), nn.Identity(), nn.Identity()


def test_two_overlapping_renders_leave_no_step_cache_patch_behind() -> None:
    from diffsynth.nvs import camera_branch
    from diffsynth.pipelines import minimax_h3_nvs as nvs

    def patched() -> tuple[object, ...]:
        return nvs.model_fn_minimax_h3_nvs, camera_branch.camera_branch_inputs, camera_branch._apply_rope, camera_branch._time_rope

    originals: tuple[object, ...] = patched()
    memory = MemoryManager(available_bytes=lambda: 200 * 2**30)
    memory.register("dit", Recorder([]))
    dit = FakeDit()
    first_is_rendering = threading.Event()
    seen: list[bool] = []

    def render() -> None:
        seen.append(patched() != originals)
        first_is_rendering.set()
        time.sleep(0.2)

    entry = gpu_entry(memory, render, step_cache_dit=dit)
    first, second = threading.Thread(target=entry), threading.Thread(target=entry)
    first.start()
    assert first_is_rendering.wait(timeout=5)
    second.start()
    first.join()
    second.join()
    assert seen == [True, True]
    assert all(now is before for now, before in zip(patched(), originals, strict=True))
    assert all("forward" not in vars(module) for module in (dit.condition_proj, dit.token_refiner, dit.rope))
