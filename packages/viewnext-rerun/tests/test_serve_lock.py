"""The RTX 5090 wrappers in serve.py: a multi-view model runs under the memory lock, like renders and encodes."""

import gc
import io
import threading
import time
import weakref
from typing import ClassVar, Literal

import numpy as np
import pytest
from monopriors.models.multiview.multiview_model import MultiviewPred
from monopriors.models.multiview.multiview_predictor import CheckpointUnavailableError, MultiviewPredictor, MultiviewPredictorConfig
from numpy import ndarray
from PIL import Image
from simplecv.camera_parameters import Extrinsics, Intrinsics, PinholeParameters
from torch import nn

from viewnext_rerun.apis.serve import gpu_entry, offered_model, vae_offloaded_on_error
from viewnext_rerun.lift_blob import Lift, pack_lift
from viewnext_rerun.runtime.geometry import LoadedGeometry
from viewnext_rerun.runtime.memory import GIB, MemoryManager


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


class FakePredictor(MultiviewPredictor):
    """A loaded multi-view model that answers one flat photo per photo."""

    log: ClassVar[list[str]]
    memory: ClassVar[MemoryManager]

    def __init__(self, config: MultiviewPredictorConfig) -> None:
        self.config = config

    def to(self, device: Literal["cuda", "cpu"]) -> None:
        self.log.append(f"to {device}")

    def __call__(self, rgb_list: list[ndarray], **_options: object) -> list[MultiviewPred]:
        self.log.append(f"model, lock held: {_lock_taken_elsewhere(self.memory)}")
        camera = PinholeParameters(
            name="camera", intrinsics=Intrinsics(camera_conventions="RDF", fl_x=20.0, fl_y=20.0, cx=8.0, cy=8.0, width=16, height=16),
            extrinsics=Extrinsics(cam_R_world=np.eye(3), cam_t_world=np.zeros(3)),
        )
        return [MultiviewPred("camera", photo, np.ones((16, 16), np.float32), None, camera) for photo in rgb_list]


class FakeLifter:
    def __init__(self, log: list[str], memory: MemoryManager) -> None:
        self.log, self.memory = log, memory

    def lift(self, image_bytes: bytes, fov_x: float | None = None, max_side: int = 1024) -> bytes:
        self.log.append(f"lift, lock held: {_lock_taken_elsewhere(self.memory)}")
        header = {"width": 16, "height": 16, "count": 256}
        return pack_lift(Lift(header, np.arange(256, dtype=np.uint32), np.ones((256, 3), np.float32), np.zeros((256, 3), np.uint8)))


def _offer(gpu: "FakeGpu", monkeypatch: pytest.MonkeyPatch, *, parked: bool) -> LoadedGeometry:
    monkeypatch.setattr(FakePredictor, "log", gpu.log, raising=False)
    monkeypatch.setattr(FakePredictor, "memory", gpu.memory, raising=False)
    monkeypatch.setattr("viewnext_rerun.apis.serve.MultiviewPredictor", FakePredictor)
    offered = offered_model("loopmap", FakeLifter(gpu.log, gpu.memory), gpu.memory, parked=parked)
    assert offered.label == "LoopMap" and isinstance(offered.loaded, LoadedGeometry)
    return offered.loaded


def _photos() -> list[bytes]:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buffer, format="PNG")
    return [buffer.getvalue()] * 2


@pytest.mark.parametrize(("parked", "before", "after"), [(True, ["to cuda"], ["to cpu"]), (False, [], [])])
def test_a_multi_view_job_visits_the_gpu_under_the_memory_lock_and_moge_lifts_after_it_left(
    monkeypatch: pytest.MonkeyPatch, parked: bool, before: list[str], after: list[str]
) -> None:
    gpu = FakeGpu(20)
    jobs = _offer(gpu, monkeypatch, parked=parked)
    assert gpu.log == after  # parked right after loading
    gpu.log.clear()
    jobs.reconstruct(_photos(), 1024)
    assert gpu.log == [*before, "model, lock held: True", *after, "lift, lock held: True", "lift, lock held: True"]


def test_a_model_that_cannot_load_is_offered_with_the_reason_and_without_cli_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    class Refusing(MultiviewPredictor):
        def __init__(self, config: MultiviewPredictorConfig) -> None:
            raise CheckpointUnavailableError("It is gated: run `hf auth login`.", "--some-cli-flag")

    monkeypatch.setattr("viewnext_rerun.apis.serve.MultiviewPredictor", Refusing)
    gpu = FakeGpu(20)
    assert offered_model("dmap", FakeLifter([], gpu.memory), gpu.memory, parked=True).loaded == "It is gated: run `hf auth login`."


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


class FakeGpu:
    """A GPU whose free memory grows when the DiT leaves it."""

    def __init__(self, free_gib: int, dit_gib: int = 10) -> None:
        self.free, self.dit, self.log = free_gib * GIB, dit_gib * GIB, list[str]()
        self.memory = MemoryManager(available_bytes=lambda: 200 * GIB, gpu_available_bytes=lambda: self.free, log=lambda line: None)
        self.memory.register("dit", self)

    def release(self) -> None:
        self.log.append("release")
        self.free += self.dit

    def restore(self) -> None:
        self.log.append("restore")
        self.free -= self.dit


@pytest.mark.parametrize(("free_gib", "events"), [(8, ["to cuda", "to cpu"]), (4, ["release", "to cuda", "to cpu", "restore"])])
def test_the_dit_leaves_the_gpu_only_when_the_visitor_does_not_fit_beside_it(free_gib: int, events: list[str]) -> None:
    gpu = FakeGpu(free_gib)
    with gpu.memory.visiting("LoopMap", FakeWeights(gpu.log), 6 * GIB):
        assert _lock_taken_elsewhere(gpu.memory)
    assert gpu.log == events


def test_a_visitor_that_does_not_fit_even_without_the_dit_is_refused_before_its_weights_move() -> None:
    gpu = FakeGpu(free_gib=4, dit_gib=1)
    with pytest.raises(MemoryError, match=r"LoopMap needs 6\.0 GiB of GPU memory but only 5\.0 GiB"), gpu.memory.visiting("LoopMap", FakeWeights(gpu.log), 6 * GIB):
        gpu.log.append("run")
    assert gpu.log == ["release", "restore"]


@pytest.mark.parametrize("parked", [True, False])
@pytest.mark.parametrize("link", ["cause", "context"])
def test_a_failed_visit_keeps_nothing_of_the_run_alive(link: str, parked: bool) -> None:
    """A library may wrap an out-of-memory error; the first error's frames hold the tensors just the same."""
    held: list[weakref.ref] = []

    def infer() -> None:
        buffer = nn.Linear(1, 1)
        held.append(weakref.ref(buffer))
        raise RuntimeError("CUDA out of memory")

    def run() -> None:
        try:
            infer()
        except RuntimeError as error:
            raise ValueError("inference failed") from (error if link == "cause" else None)

    with pytest.raises(ValueError, match="inference failed") as failure, FakeGpu(20).memory.visiting("LoopMap", FakeWeights([]) if parked else None, GIB):
        run()
    gc.collect()
    assert failure.value is not None and held[0]() is None


@pytest.mark.parametrize("parked", [True, False])
def test_the_gpu_peak_of_a_run_is_measured_inside_its_turn(monkeypatch: pytest.MonkeyPatch, parked: bool) -> None:
    """A request that waits for a render must not reset that render's peak."""
    import torch

    gpu = FakeGpu(20)
    memory: MemoryManager = gpu.memory
    jobs = _offer(gpu, monkeypatch, parked=parked)
    resets: list[bool] = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: resets.append(_lock_taken_elsewhere(memory)))
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    jobs.reconstruct(_photos(), 1024)
    assert resets == [True]


class TooLargeWeights(FakeWeights):
    """Weights that run out of GPU memory on their way in, after a part has moved."""

    def to(self, device: str) -> "TooLargeWeights":
        super().to(device)
        if device == "cuda":
            raise RuntimeError("CUDA out of memory")
        return self


def test_weights_that_do_not_fit_leave_the_gpu_again_and_the_dit_comes_back() -> None:
    gpu = FakeGpu(free_gib=0)
    with pytest.raises(RuntimeError, match="out of memory"), gpu.memory.visiting("LoopMap", TooLargeWeights(gpu.log), GIB):
        gpu.log.append("run")
    assert gpu.log == ["release", "to cuda", "to cpu", "restore"]
