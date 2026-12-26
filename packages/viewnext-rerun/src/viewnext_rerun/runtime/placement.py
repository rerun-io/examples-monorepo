"""GPU weight placement and async PCIe streaming for H3 routes (`bf16-resident`, `bf16-offload`, `bf16-fast`, `bf16-low-vram`, `mxfp8-low-vram`)."""

import functools
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias, get_args

import torch
from torch.utils.hooks import RemovableHandle

from viewnext_rerun.runtime.adaln import AdalnReport, reduce_adaln
from viewnext_rerun.runtime.fast_route import FAST_ROUTES, prepare_fast_vae
from viewnext_rerun.runtime.memory import (
    GIB,
    PackedBlockSlabs,
    module_bytes,
    pack_block_slabs,
    pin_slots,
    point_slots,
    slice_slab_views,
    slot_tensor,
    tensor_slots,
)

Route: TypeAlias = Literal["bf16-resident", "bf16-offload", "bf16-fast", "bf16-low-vram", "mxfp8-low-vram"]
ROUTES: tuple[Route, ...] = get_args(Route)
LOW_VRAM_ROUTES: tuple[Route, ...] = ("bf16-low-vram", "mxfp8-low-vram")
MXFP8_DIT_ROUTES: tuple[Route, ...] = ("mxfp8-low-vram",)
RESIDENT_MIN_BYTES: int = 90 * GIB
SMALL_GPU_ROUTE: Route = "bf16-low-vram"
OFFLOAD_BUDGET_BYTES: int = 21 * GIB
STREAM_SLOTS: int = 2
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


class HostCopy:
    def __init__(self, module: torch.nn.Module, device: torch.device) -> None:
        self.module, self.device, self.on_gpu = module, device, False
        self.slots = tensor_slots(module)
        self.host = pin_slots(self.slots)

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
    """Stream blocks from pinned host memory through `slots` GPU buffers ahead of compute.

    With `wrap`, the last blocks prefetch the first ones for the next forward pass and the hooks stay for good
    (the DiT). Without it, the stream ends at the last block and the caller calls `close()` after one pass.
    With `lazy_buffers`, GPU slot buffers are allocated on demand via `ensure_buffers()` and freed via
    `release_buffers()` so idle and non-DiT phases hold zero slot VRAM.
    """

    def __init__(
        self,
        blocks: torch.nn.ModuleList,
        streamed: tuple[int, ...],
        device: torch.device,
        slots: int = STREAM_SLOTS,
        *,
        host: dict[int, list[torch.Tensor]] | PackedBlockSlabs | None = None,
        wrap: bool = True,
        lazy_buffers: bool = False,
    ) -> None:
        if wrap and len(streamed) % slots:
            raise ValueError(f"{len(streamed)} streamed blocks are not a multiple of {slots} slots")
        self.order: tuple[int, ...] = streamed
        self.device: torch.device = device
        self.slots: int = slots
        self.wrap: bool = wrap
        self.layout: dict[int, list[tuple[torch.nn.Module, str, bool]]] = {i: tensor_slots(blocks[i]) for i in streamed}
        self._packed: PackedBlockSlabs | None = None
        self._host_slabs: dict[int, torch.Tensor] = {}
        self._gpu_slabs: list[torch.Tensor] = []
        if isinstance(host, PackedBlockSlabs):
            self._packed = host
            self.host: dict[int, list[torch.Tensor]] = {idx: host.views[pos] for pos, idx in enumerate(streamed)}
            self._host_slabs = {idx: host.slabs[pos] for pos, idx in enumerate(streamed)}
            for idx in streamed:
                point_slots(self.layout[idx], self.host[idx])
        elif host is not None:
            self.host = host
        else:
            raw_blocks: list[list[torch.Tensor]] = [
                [slot_tensor(o, n, is_p) for o, n, is_p in self.layout[idx]] for idx in streamed
            ]
            packed: PackedBlockSlabs = pack_block_slabs(raw_blocks)
            self._packed = packed
            self.host = {idx: packed.views[pos] for pos, idx in enumerate(streamed)}
            self._host_slabs = {idx: packed.slabs[pos] for pos, idx in enumerate(streamed)}
            for idx in streamed:
                point_slots(self.layout[idx], self.host[idx])
        self.buffers: list[list[torch.Tensor]] = []
        self.owner: list[int | None] = [None] * slots
        self.ready: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(slots)]
        self.free: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(slots)]
        self.copy_stream: torch.cuda.Stream = torch.cuda.Stream(device)
        self.position: dict[int, int] = {idx: p for p, idx in enumerate(streamed)}
        self.handles: list[RemovableHandle] = []
        for idx in streamed:
            self.handles.append(blocks[idx].register_forward_pre_hook(functools.partial(self._before, idx)))
            # always_call: after a block raises, its parameters must point back at host memory, not at the shared GPU buffer.
            self.handles.append(blocks[idx].register_forward_hook(functools.partial(self._after, idx), always_call=True))
        if not lazy_buffers:
            self.ensure_buffers()

    def ensure_buffers(self) -> None:
        """Allocate the GPU streaming slot buffers if absent and prefetch the initial blocks."""
        if self.buffers:
            return
        if self._packed is not None:
            self._gpu_slabs = [
                torch.empty(self._packed.slab_bytes, dtype=torch.uint8, device=self.device) for _ in range(self.slots)
            ]
            self.buffers = [slice_slab_views(slab, self._packed.layout) for slab in self._gpu_slabs]
        else:
            self.buffers = [[torch.empty_like(t, device=self.device) for t in self.host[self.order[0]]] for _ in range(self.slots)]
        self.owner = [None] * self.slots
        # The allocator may hand out memory that work queued on this stream still uses; the copies below run on another stream.
        self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
        for idx in self.order[: self.slots]:
            self._fetch(idx)

    def release_buffers(self) -> None:
        """Drop the GPU streaming slot buffers while keeping the hooks and pinned host slabs intact."""
        if not self.buffers:
            return
        torch.cuda.synchronize(self.device)
        for idx in self.order:
            point_slots(self.layout[idx], self.host[idx])
        self.owner = [None] * self.slots
        self.buffers = []
        self._gpu_slabs = []

    def _fetch(self, index: int) -> None:
        slot = self.position[index] % self.slots
        self.copy_stream.wait_event(self.free[slot])
        with torch.cuda.stream(self.copy_stream):
            if self._gpu_slabs:
                self._gpu_slabs[slot].copy_(self._host_slabs[index], non_blocking=True)
            else:
                for tgt, src in zip(self.buffers[slot], self.host[index], strict=True):
                    tgt.copy_(src, non_blocking=True)
            self.ready[slot].record(self.copy_stream)
        self.owner[slot] = index

    def _before(self, index: int, _block: torch.nn.Module, _args: tuple) -> None:
        if not self.buffers:
            self.ensure_buffers()
        slot = self.position[index] % self.slots
        if self.owner[slot] != index:
            self._fetch(index)
        torch.cuda.current_stream(self.device).wait_event(self.ready[slot])
        point_slots(self.layout[index], self.buffers[slot])

    def _after(self, index: int, _block: torch.nn.Module, _args: tuple, _out: object) -> None:
        slot = self.position[index] % self.slots
        self.free[slot].record(torch.cuda.current_stream(self.device))
        point_slots(self.layout[index], self.host[index])
        upcoming: int = self.position[index] + self.slots
        if self.wrap or upcoming < len(self.order):
            self._fetch(self.order[upcoming % len(self.order)])

    def close(self) -> None:
        """Remove the hooks, point every block back at host memory and drop the GPU buffers."""
        self.release_buffers()
        for handle in self.handles:
            handle.remove()
        self.handles = []


@dataclass(slots=True)
class Placement:
    route: Route
    adaln_rank: int = 0
    adaln_error: float = 0.0
    resident_blocks: int = 0
    streamed_blocks: int = 0
    gpu_weight_bytes: int = 0
    vae_quant_linears: int = 0
    seconds: float = 0.0
    vae: HostCopy | None = field(default=None, repr=False)
    streamer: BlockStreamer | None = field(default=None, repr=False)


def _move_non_block(dit: torch.nn.Module, device: torch.device, *, exclude_children: tuple[str, ...] = ()) -> None:
    skip: set[str] = {"blocks", *exclude_children}
    for name, child in dit.named_children():
        if name not in skip:
            child.to(device)
    for p in list(dit._parameters.values()):
        if p is not None:
            p.data = p.data.to(device)
    for name, buf in list(dit._buffers.items()):
        if buf is not None:
            dit._buffers[name] = buf.to(device)


def place_dit_and_children(
    nvs: Any,
    device: torch.device,
    budget_bytes: int,
    *,
    low_vram: bool = False,
    mxfp8_dit: bool = False,
) -> tuple[AdalnReport, StreamPlan, BlockStreamer | None]:
    """Reduce AdaLN, place resident DiT blocks and non-VAE children on `device`, and stream remaining blocks."""
    pipe, dit = nvs.pipe, nvs.pipe.dit
    adaln: AdalnReport = reduce_adaln(dit)
    if mxfp8_dit:
        from viewnext_rerun.runtime.low_vram import quantize_dit_blocks_mxfp8

        quantize_dit_blocks_mxfp8(dit, device)
    exclude: tuple[str, ...] = ("token_refiner",) if low_vram and hasattr(dit, "token_refiner") else ()
    _move_non_block(dit, device, exclude_children=exclude)
    block_bytes: int = module_bytes(dit.blocks[-1])
    other: int = sum(
        module_bytes(child) for name, child in dit.named_children() if name not in ("blocks", *exclude)
    )
    if low_vram and budget_bytes == 0:
        plan: StreamPlan = StreamPlan((), tuple(range(len(dit.blocks))), other + STREAM_SLOTS * block_bytes)
    else:
        plan = plan_streaming(len(dit.blocks), block_bytes, other, budget_bytes)
    for index in plan.resident:
        dit.blocks[index].to(device)
    streamer: BlockStreamer | None = (
        BlockStreamer(dit.blocks, plan.streamed, device, lazy_buffers=low_vram) if plan.streamed else None
    )
    if low_vram:
        from viewnext_rerun.runtime.low_vram import install_low_vram_attention, install_low_vram_mlp, wrap_on_demand_refiner

        if hasattr(dit, "token_refiner"):
            wrap_on_demand_refiner(dit, device)
        install_low_vram_attention(dit)
        install_low_vram_mlp(dit)
    for child_owner, exclude_owner in ((pipe, ("dit", "video_vae")), (nvs, ("pipe",))):
        for name, child in child_owner.named_children():
            if name not in exclude_owner:
                child.to(device)
    return adaln, plan, streamer


def attach_vae_host_copy(pipe: Any, vae: torch.nn.Module, device: torch.device) -> HostCopy:
    """Keep `vae` in pinned host memory and onload/offload it around `pipe.load_models_to_device`."""
    host_copy: HostCopy = HostCopy(vae, device)
    orig_load = pipe.load_models_to_device

    def load_with_vae(names: Any) -> Any:
        if "video_vae" in names:
            host_copy.onload()
        else:
            host_copy.offload()
            torch.cuda.empty_cache()
        return orig_load(names)

    pipe.load_models_to_device = load_with_vae
    return host_copy


def place(nvs: Any, route: Route, device: torch.device, offload_budget_bytes: int, log: Callable[[str], None] = print) -> Placement:
    started: float = time.time()
    pipe = nvs.pipe
    low_vram: bool = route in LOW_VRAM_ROUTES
    mxfp8_dit: bool = route in MXFP8_DIT_ROUTES
    adaln, plan, streamer = place_dit_and_children(nvs, device, offload_budget_bytes, low_vram=low_vram, mxfp8_dit=mxfp8_dit)
    log(f"placement: AdaLN rank {adaln.rank} (curve error {adaln.error:.1e}), {adaln.freed_bytes / GIB:.1f} GiB of dense AdaLN dropped")
    vae: HostCopy | None = None
    vae_quant_linears: int = 0
    if low_vram:
        from viewnext_rerun.runtime.low_vram import prepare_low_vram_vae

        vae_quant_linears = prepare_low_vram_vae(pipe, device, streamer)
    elif route in FAST_ROUTES:
        vae_quant_linears = prepare_fast_vae(pipe, device)
    else:
        vae = attach_vae_host_copy(pipe, pipe.video_vae, device)
    torch.cuda.empty_cache()
    placement = Placement(
        route=route,
        adaln_rank=adaln.rank,
        adaln_error=adaln.error,
        resident_blocks=len(plan.resident),
        streamed_blocks=len(plan.streamed),
        gpu_weight_bytes=plan.gpu_bytes,
        vae_quant_linears=vae_quant_linears,
        seconds=time.time() - started,
        vae=vae,
        streamer=streamer,
    )
    log(f"placement: {placement}, GPU allocated {torch.cuda.memory_allocated(device) / GIB:.1f} GiB")
    return placement


def install(route: Route, offload_budget_bytes: int, log: Callable[[str], None] = print) -> None:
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
