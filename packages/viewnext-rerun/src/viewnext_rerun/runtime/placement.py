"""GPU weight placement and async PCIe streaming for H3 routes (`bf16-resident`, `bf16-offload`, `bf16-fast`)."""

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, get_args

import torch

from viewnext_rerun.runtime.adaln import reduce_adaln
from viewnext_rerun.runtime.fast_route import FAST_ROUTES, FastConfig, place_fast
from viewnext_rerun.runtime.memory import GIB, module_bytes, point_slot, point_slots, slot_tensor, tensor_slots

Route: TypeAlias = Literal["bf16-resident", "bf16-offload", "bf16-fast"]
ROUTES: tuple[Route, ...] = get_args(Route)
RESIDENT_MIN_BYTES, SMALL_GPU_ROUTE, OFFLOAD_BUDGET_BYTES, STREAM_SLOTS = 90 * GIB, "bf16-fast", 21 * GIB, 2
# The fast routes decode with MXFP8 `F.scaled_mm`, which only Blackwell (sm_120) and later GPUs run.
FAST_MIN_CAPABILITY: tuple[int, int] = (12, 0)


def resolve_route(requested: str, gpu_total_bytes: int, gpu_capability: tuple[int, int]) -> Route:
    fast_runs: bool = gpu_capability >= FAST_MIN_CAPABILITY
    if requested == "auto":
        if gpu_total_bytes >= RESIDENT_MIN_BYTES:
            return "bf16-resident"
        return SMALL_GPU_ROUTE if fast_runs else "bf16-offload"
    if requested not in ROUTES:
        raise ValueError(f"VIEWNEXT_DIT_ROUTE must be auto or one of {ROUTES}, got {requested!r}")
    if requested in FAST_ROUTES and not fast_runs:
        need, got = ".".join(map(str, FAST_MIN_CAPABILITY)), ".".join(map(str, gpu_capability))
        raise ValueError(f"VIEWNEXT_DIT_ROUTE={requested} needs a GPU with compute capability {need} or later (MXFP8), got {got}; use bf16-offload")
    return requested


@dataclass(frozen=True, slots=True)
class StreamPlan:
    resident: tuple[int, ...]
    streamed: tuple[int, ...]
    gpu_bytes: int


def plan_streaming(num_blocks: int, block_bytes: int, other_bytes: int, budget_bytes: int, slots: int = STREAM_SLOTS) -> StreamPlan:
    if other_bytes + num_blocks * block_bytes <= budget_bytes:
        return StreamPlan(tuple(range(num_blocks)), (), other_bytes + num_blocks * block_bytes)
    resident = min((budget_bytes - other_bytes) // block_bytes - slots, num_blocks - slots)
    resident -= (num_blocks - resident) % slots
    if resident < 0:
        raise MemoryError(f"{slots} streaming slots of {block_bytes / GIB:.2f} GiB do not fit {budget_bytes / GIB:.1f} GiB")
    return StreamPlan(tuple(range(resident)), tuple(range(resident, num_blocks)), other_bytes + (resident + slots) * block_bytes)


def _pin(layout: list[tuple[torch.nn.Module, str, bool]]) -> list[torch.Tensor]:
    pinned: list[torch.Tensor] = []
    for owner, name, is_p in layout:
        t = slot_tensor(owner, name, is_p).detach().to("cpu").pin_memory()
        point_slot(owner, name, is_p, t)
        pinned.append(t)
    return pinned


class HostCopy:
    def __init__(self, module: torch.nn.Module, device: torch.device) -> None:
        self.module, self.device, self.on_gpu = module, device, False
        self.slots = tensor_slots(module)
        self.host = _pin(self.slots)

    def onload(self) -> None:
        if not self.on_gpu:
            point_slots(self.slots, [p.to(self.device, non_blocking=True) for p in self.host])
            self.on_gpu = True

    def offload(self) -> None:
        if self.on_gpu:
            point_slots(self.slots, self.host)
            for mod in self.module.modules():
                mod.__dict__.pop("_frame_weight", None)
            self.on_gpu = False


class BlockStreamer:
    """Stream DiT blocks from pinned host memory through `slots` GPU buffers ahead of compute."""

    def __init__(self, blocks: torch.nn.ModuleList, streamed: tuple[int, ...], device: torch.device, slots: int = STREAM_SLOTS) -> None:
        if len(streamed) % slots:
            raise ValueError(f"{len(streamed)} streamed blocks are not a multiple of {slots} slots")
        self.order, self.device, self.slots = streamed, device, slots
        self.layout = {i: tensor_slots(blocks[i]) for i in streamed}
        self.host = {i: _pin(self.layout[i]) for i in streamed}
        self.buffers = [[torch.empty_like(t, device=device) for t in self.host[streamed[0]]] for _ in range(slots)]
        self.owner: list[int | None] = [None] * slots
        self.ready, self.free = [torch.cuda.Event() for _ in range(slots)], [torch.cuda.Event() for _ in range(slots)]
        self.copy_stream, self.position = torch.cuda.Stream(device), {idx: p for p, idx in enumerate(streamed)}
        for idx in streamed:
            blocks[idx].register_forward_pre_hook(functools.partial(self._before, idx))
            # always_call: after a block raises, its parameters must point back at host memory, not at the shared GPU buffer.
            blocks[idx].register_forward_hook(functools.partial(self._after, idx), always_call=True)
        for idx in streamed[:slots]:
            self._fetch(idx)

    def _fetch(self, index: int) -> None:
        slot = self.position[index] % self.slots
        self.copy_stream.wait_event(self.free[slot])
        with torch.cuda.stream(self.copy_stream):
            for tgt, src in zip(self.buffers[slot], self.host[index], strict=True):
                tgt.copy_(src, non_blocking=True)
            self.ready[slot].record(self.copy_stream)
        self.owner[slot] = index

    def _before(self, index: int, _block: torch.nn.Module, _args: tuple) -> None:
        slot = self.position[index] % self.slots
        if self.owner[slot] != index:
            self._fetch(index)
        torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
        point_slots(self.layout[index], self.buffers[slot])

    def _after(self, index: int, _block: torch.nn.Module, _args: tuple, _out: object) -> None:
        slot = self.position[index] % self.slots
        self.free[slot].record(torch.cuda.current_stream(self.device))
        point_slots(self.layout[index], self.host[index])
        self._fetch(self.order[(self.position[index] + self.slots) % len(self.order)])


@dataclass(slots=True)
class Placement:
    route: Route
    adaln_rank: int = 0
    adaln_error: float = 0.0
    resident_blocks: int = 0
    streamed_blocks: int = 0
    gpu_weight_bytes: int = 0
    seconds: float = 0.0
    vae: HostCopy | None = field(default=None, repr=False)
    streamer: BlockStreamer | None = field(default=None, repr=False)

    def summary(self) -> dict[str, float | int | str]:
        return {"route": self.route, "adaln_rank": self.adaln_rank, "adaln_error": self.adaln_error, "resident_blocks": self.resident_blocks, "streamed_blocks": self.streamed_blocks, "gpu_weight_gib": round(self.gpu_weight_bytes / GIB, 2), "place_s": round(self.seconds, 1)}


def _move_non_block(dit: torch.nn.Module, device: torch.device) -> None:
    for name, child in dit.named_children():
        if name != "blocks":
            child.to(device)
    for p in list(dit._parameters.values()):
        if p is not None:
            p.data = p.data.to(device)
    for name, buf in list(dit._buffers.items()):
        if buf is not None:
            dit._buffers[name] = buf.to(device)


def place(nvs: Any, route: Route, device: torch.device, offload_budget_bytes: int = OFFLOAD_BUDGET_BYTES, log: Callable[[str], None] = print) -> Placement:
    started = time.time()
    if route in FAST_ROUTES:
        fi = place_fast(nvs, FastConfig.from_env(route), device, log=log, offload_budget_bytes=offload_budget_bytes)
        s = fi["summary"]
        return Placement(route=route, adaln_rank=int(s["adaln_rank"]), resident_blocks=int(s["resident_blocks"]), streamed_blocks=int(s["streamed_blocks"]), gpu_weight_bytes=int(s["dit_weight_gib"] * GIB), seconds=float(s["place_s"]), vae=fi["vae_host"], streamer=fi["streamer"])
    pipe, dit, placement = nvs.pipe, nvs.pipe.dit, Placement(route=route)
    adaln = reduce_adaln(dit)
    placement.adaln_rank, placement.adaln_error = adaln.rank, adaln.error
    log(f"placement: AdaLN rank {adaln.rank} (curve error {adaln.error:.1e}), {adaln.freed_bytes / GIB:.1f} GiB of dense AdaLN dropped")
    _move_non_block(dit, device)
    other = module_bytes(dit) - sum(module_bytes(b) for b in dit.blocks)
    plan = plan_streaming(len(dit.blocks), module_bytes(dit.blocks[-1]), other, offload_budget_bytes)
    for index in plan.resident:
        dit.blocks[index].to(device)
    if plan.streamed:
        placement.streamer = BlockStreamer(dit.blocks, plan.streamed, device)
    placement.resident_blocks, placement.streamed_blocks, placement.gpu_weight_bytes = len(plan.resident), len(plan.streamed), plan.gpu_bytes
    for child_owner, exclude in ((pipe, ("dit", "video_vae")), (nvs, ("pipe",))):
        for name, child in child_owner.named_children():
            if name not in exclude:
                child.to(device)
    vae, orig_load = HostCopy(pipe.video_vae, device), pipe.load_models_to_device
    placement.vae = vae
    pipe.load_models_to_device = lambda names: (vae.onload() if "video_vae" in names else (vae.offload(), torch.cuda.empty_cache()), orig_load(names))[-1]
    torch.cuda.empty_cache()
    placement.seconds = time.time() - started
    log(f"placement: {placement.summary()}, GPU allocated {torch.cuda.memory_allocated(device) / GIB:.1f} GiB")
    return placement


def install(route: Route, offload_budget_bytes: int = OFFLOAD_BUDGET_BYTES, log: Callable[[str], None] = print) -> None:
    if route == "bf16-resident":
        raise ValueError("bf16-resident keeps app.py's own .to; install() is for the small-GPU routes")
    from diffsynth.diffusion.base_pipeline import BasePipeline
    from diffsynth.nvs.video import MiniMaxH3VideoNVSPipeline

    nvs_cls: Any = MiniMaxH3VideoNVSPipeline
    base_cls: Any = BasePipeline
    nvs_to, base_to = nvs_cls.to, base_cls.to

    def placed_nvs_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        device, *_ = torch._C._nn._parse_to(*args, **kwargs)
        if device is None or device.type != "cuda":
            return nvs_to(self, *args, **kwargs)
        if getattr(self, "placement", None) is None:
            idx = device.index if device.index is not None else torch.cuda.current_device()
            self.__dict__["placement"] = place(self, route, torch.device("cuda", idx), offload_budget_bytes, log)
            self.pipe.__dict__["placed"] = True
        return self

    def placed_base_to(self: Any, *args: Any, **kwargs: Any) -> Any:
        device, *_ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None and device.type == "cuda" and getattr(self, "placed", False):
            self.device = device
            return self
        return base_to(self, *args, **kwargs)

    nvs_cls.to, base_cls.to = placed_nvs_to, placed_base_to
