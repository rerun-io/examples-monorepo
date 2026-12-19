"""Blackwell accelerated execution routes (`bf16-fast` exact DiT + MXFP8 VAE + warm caption)."""

from __future__ import annotations

import contextlib
import functools
import os
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias, get_args

import torch
import torch.nn as nn

from viewnext_rerun.kernels.derived_cache import cache_key, load_quantized_dit, save_quantized_dit
from viewnext_rerun.kernels.fast_vae import VaeAttentionMode, decode_image_latents_batched, install_fast_vae
from viewnext_rerun.kernels.quant_blackwell import QuantFormat, quantize_linear
from viewnext_rerun.kernels.step_cache import install_step_cache
from viewnext_rerun.runtime.adaln import reduce_adaln
from viewnext_rerun.runtime.memory import GIB, HostSwap, MemoryManager, PartialHostSwap, Swappable, module_bytes, slot_tensor, tensor_slots

FastRouteName: TypeAlias = Literal["bf16-fast"]
FAST_ROUTES: tuple[FastRouteName, ...] = get_args(FastRouteName)
QUANT_FORMATS: tuple[QuantFormat, ...] = get_args(QuantFormat)
VAE_ATTENTION_MODES: tuple[VaeAttentionMode, ...] = get_args(VaeAttentionMode)
# Gemma 4 E4B peaks at about 9.2 GiB of VRAM once its per-layer table stays on the CPU. Releasing 10 GiB of
# resident DiT blocks (14 of them) makes that room and keeps the pinned copy and the restore small.
DIT_RELEASE_FOR_GEMMA_BYTES: int = 10 * GIB
VAE_CHECKPOINT: str = "FL2VA/video_vae/source/model.safetensors"
# Free VRAM that Gemma needs before it loads. It is 1 GiB above the release: with less than about 1 GiB free
# before a caption, the partial release is not enough and the rest of the DiT goes too.
GEMMA_MIN_FREE_VRAM_BYTES: int = DIT_RELEASE_FOR_GEMMA_BYTES + GIB


def _env_choice[T: str](name: str, options: tuple[T, ...], default: T) -> T:
    picked: str = os.environ.get(name, "").strip() or default
    for option in options:
        if option == picked:
            return option
    raise ValueError(f"{name} must be one of {options}, got {picked!r}")


def _env_flag(name: str, default: bool) -> bool:
    return _env_choice(name, ("0", "1"), "1" if default else "0") == "1"


def _env_optional_int(name: str, default: int) -> int | None:
    """An unset variable gives `default`; a variable set to nothing gives None (keep the upstream value)."""
    raw: str = os.environ.get(name, str(default)).strip()
    return int(raw) if raw else None


@dataclass(frozen=True, slots=True)
class FastConfig:
    route: FastRouteName = "bf16-fast"
    vae_quant: QuantFormat = "mxfp8"
    vae_attention: VaeAttentionMode = "sage"
    vae_resident: bool = True
    vae_max_batch: int = 8
    vae_tile_overlap: int | None = 32
    vae_image_repeat: int | None = 4
    vae_image_frame: int | None = 3
    fast_caption: bool = True
    fast_postprocess: bool = True
    cache_dir: Path | None = None
    step_cache: bool = True
    pinned_swap: bool = True
    gemma_cpu_ple: bool = True
    preload_caption: bool = False

    @staticmethod
    def from_env(route: str = "bf16-fast") -> FastConfig:
        fast: FastRouteName | None = next((r for r in FAST_ROUTES if r == route), None)
        if fast is None:
            raise ValueError(f"route {route!r} is not one of the fast routes {FAST_ROUTES}")
        cache_dir: str = os.environ.get("VIEWNEXT_CACHE_DIR", "").strip()
        return FastConfig(
            route=fast,
            vae_quant=_env_choice("VIEWNEXT_VAE_QUANT", QUANT_FORMATS, "mxfp8"),
            vae_attention=_env_choice("VIEWNEXT_VAE_ATTENTION", VAE_ATTENTION_MODES, "sage"),
            vae_resident=_env_flag("VIEWNEXT_VAE_RESIDENT", True),
            vae_max_batch=int(os.environ.get("VIEWNEXT_VAE_MAX_BATCH", "8")),
            vae_tile_overlap=_env_optional_int("VIEWNEXT_VAE_TILE_OVERLAP", 32),
            vae_image_repeat=_env_optional_int("VIEWNEXT_VAE_IMAGE_REPEAT", 4),
            vae_image_frame=_env_optional_int("VIEWNEXT_VAE_IMAGE_FRAME", 3),
            fast_caption=_env_flag("VIEWNEXT_FAST_CAPTION", True),
            fast_postprocess=_env_flag("VIEWNEXT_FAST_POSTPROCESS", True),
            cache_dir=Path(cache_dir) if cache_dir else None,
            step_cache=_env_flag("VIEWNEXT_STEP_CACHE", True),
            pinned_swap=_env_flag("VIEWNEXT_PINNED_SWAP", True),
            gemma_cpu_ple=_env_flag("VIEWNEXT_GEMMA_CPU_PLE", True),
            preload_caption=_env_flag("VIEWNEXT_PRELOAD_CAPTION", False),
        )


def quantize_vae_decoder_blackwell(vae: Any, device: torch.device, fmt: QuantFormat) -> int:
    if fmt == "bf16":
        vae.to(device)
        return 0
    count = 0
    with torch.no_grad():
        for block in vae.decoder.transformer_blocks:
            block.to(device)
            for parent, attr in ((block.attn, "to_qkv"), (block.attn, "to_out"), (block.ff, "w1"), (block.ff, "w2")):
                if isinstance((lin := getattr(parent, attr)), nn.Linear) and lin.in_features % 32 == 0 and lin.out_features % 32 == 0:
                    setattr(parent, attr, quantize_linear(lin, fmt))
                    count += 1
        vae.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return count


def patch_batched_image_decode(max_batch: int = 24, *, tile_overlap: int | None = None, image_repeat: int | None = None, image_frame: int | None = None) -> None:
    from diffsynth.pipelines import minimax_h3_nvs as nvs_mod

    if getattr(nvs_mod, "_viewnext_batched_decode_patched", False):
        return
    orig_generate = nvs_mod.MiniMaxH3NVSPipeline.generate

    @torch.no_grad()
    def fast_generate(self: Any, images: Any, c2w: Any, intrinsics: Any, **kwargs: Any) -> Any:
        if len(c2w) - len(images) <= 1:
            return orig_generate(self, images, c2w, intrinsics, **kwargs)
        captured, ckw = [], {}
        orig_dec, orig_img = nvs_mod.decode_image_latent, self.pipe.vae_output_to_image
        nvs_mod.decode_image_latent, self.pipe.vae_output_to_image = (lambda _v, lat, **vk: (captured.append(lat), ckw.update(vk), lat)[-1]), (lambda px, **_kw: px)  # pyrefly: ignore[bad-assignment]
        try:
            raw = orig_generate(self, images, c2w, intrinsics, **kwargs)
        finally:
            nvs_mod.decode_image_latent, self.pipe.vae_output_to_image = orig_dec, orig_img
        if not captured:
            return raw
        vae = self.pipe.video_vae
        self.pipe.load_models_to_device(["video_vae"])
        stk = torch.cat(captured, dim=2)
        if tile_overlap is not None:
            ckw["tile_overlap"] = tile_overlap
        with getattr(vae, "_decode_timer", contextlib.nullcontext)():
            px = decode_image_latents_batched(vae, stk, max_batch=max_batch, image_repeat=image_repeat, image_frame_index=image_frame, **ckw)
        self.pipe.load_models_to_device([])
        return list(raw[: len(images)]) + [orig_img(px[i : i + 1], min_value=0, max_value=1) for i in range(px.shape[0])]

    nvs_mod.MiniMaxH3NVSPipeline.generate = fast_generate  # type: ignore[method-assign]
    nvs_mod._viewnext_batched_decode_patched = True  # type: ignore[attr-defined]


def place_fast(nvs: Any, cfg: FastConfig, device: torch.device, log: Callable[[str], None] = print, *, offload_budget_bytes: int | None = None) -> dict[str, Any]:
    from viewnext_rerun.runtime.placement import OFFLOAD_BUDGET_BYTES, BlockStreamer, HostCopy, _move_non_block, plan_streaming

    started, pipe, dit = time.perf_counter(), nvs.pipe, nvs.pipe.dit
    adaln = reduce_adaln(dit)
    log(f"fast_route[{cfg.route}]: AdaLN rank {adaln.rank} (err {adaln.error:.1e}), -{adaln.freed_bytes / GIB:.1f} GiB")
    _move_non_block(dit, device)
    streamer: BlockStreamer | None = None
    other = module_bytes(dit) - sum(module_bytes(b) for b in dit.blocks)
    plan = plan_streaming(len(dit.blocks), module_bytes(dit.blocks[-1]), other, int(offload_budget_bytes if offload_budget_bytes is not None else (OFFLOAD_BUDGET_BYTES + GIB)))
    for idx in plan.resident:
        dit.blocks[idx].to(device)
    if plan.streamed:
        streamer = BlockStreamer(dit.blocks, plan.streamed, device)
    for name, child in pipe.named_children():
        if name not in ("dit", "video_vae"):
            child.to(device)
    for name, child in nvs.named_children():
        if name != "pipe":
            child.to(device)
    vae, vae_q_count = pipe.video_vae, 0
    # The key carries the checkpoint's path, mtime and size: a changed VAE must not load the old quantized decoder.
    vae_key = cache_key(f"vae_dec:{cfg.vae_quant}", Path(os.environ["H3_ROOT"]) / VAE_CHECKPOINT, {"vae_quant": cfg.vae_quant, "edge": 0}, None) if cfg.cache_dir else None
    if cfg.cache_dir and vae_key and load_quantized_dit(vae.decoder, cfg.cache_dir, vae_key, device):
        vae.to(device)
        log(f"fast_route[{cfg.route}]: loaded cached VAE decoder ({cfg.vae_quant})")
    else:
        vae_q_count = quantize_vae_decoder_blackwell(vae, device, cfg.vae_quant)
        if cfg.cache_dir and vae_key and cfg.vae_quant != "bf16":
            save_quantized_dit(vae.decoder, cfg.cache_dir, vae_key, {"vae_quant": cfg.vae_quant, "edge": 0})
    install_fast_vae(vae, attention_mode=cfg.vae_attention, max_batch=cfg.vae_max_batch, tile_overlap_override=cfg.vae_tile_overlap)
    patch_batched_image_decode(max_batch=cfg.vae_max_batch, tile_overlap=cfg.vae_tile_overlap, image_repeat=cfg.vae_image_repeat, image_frame=cfg.vae_image_frame)
    vae_host: HostCopy | None = None
    if cfg.vae_resident:
        pipe.load_models_to_device = lambda _names: None
    else:
        vae_host, orig_load = HostCopy(vae, device), pipe.load_models_to_device
        pipe.load_models_to_device = lambda names: (vae_host.onload() if "video_vae" in names else (vae_host.offload(), torch.cuda.empty_cache()), orig_load(names))[-1]
    torch.cuda.empty_cache()
    summary = {"route": cfg.route, "adaln_rank": adaln.rank, "resident_blocks": len(plan.resident), "streamed_blocks": len(plan.streamed), "dit_weight_gib": round(plan.gpu_bytes / GIB, 2), "vae_quant": cfg.vae_quant, "vae_quant_linears": vae_q_count, "vae_resident": cfg.vae_resident, "vae_attention": cfg.vae_attention, "gpu_allocated_gib": round(torch.cuda.memory_allocated(device) / GIB, 2), "place_s": round(time.perf_counter() - started, 1)}
    log(f"fast_route[{cfg.route}]: {summary}")
    return {"summary": summary, "vae_host": vae_host, "streamer": streamer, "config": cfg}


def hook_vae_decode_profile(app: Any) -> None:
    """Add the batched image decode time to `app.PROFILE["vae_decode_s"]`."""

    @contextlib.contextmanager
    def timed() -> Generator[None]:
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            yield
        finally:
            torch.cuda.synchronize()
            app.PROFILE["vae_decode_s"] = app.PROFILE.get("vae_decode_s", 0.0) + (time.time() - t0)

    app.NVS.pipe.video_vae._decode_timer = timed


def with_step_cache(dit: nn.Module, function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with install_step_cache(dit):
            return function(*args, **kwargs)

    return wrapper


def resident_tail_blocks(dit: nn.Module, target_bytes: int, on_device: Callable[[torch.Tensor], bool]) -> list[nn.Module]:
    """Blocks from the end of the DiT whose device tensors add up to `target_bytes`; empty when they cannot."""
    chosen: list[nn.Module] = []
    covered: int = 0
    for block in reversed(dit.blocks):  # type: ignore[arg-type]
        nbytes: int = sum(t.nbytes for o, n, p in tensor_slots(block) if on_device(t := slot_tensor(o, n, p)))
        if nbytes:
            chosen.append(block)
            covered += nbytes
        if covered >= target_bytes:
            return chosen
    return []


def caption_dit_swap(dit: nn.Module, cfg: FastConfig, on_device: Callable[[torch.Tensor], bool] = lambda t: t.is_cuda, log: Callable[[str], None] = print) -> Swappable | None:
    """The DiT swap that makes room for Gemma, or None to keep the plain full swap `serve.adapt` registered."""
    if not cfg.pinned_swap:
        return None
    # The kept pinned copy assumes the block weights do not change after the first release.
    pinned = functools.partial(HostSwap, on_device=on_device, to_device=lambda t: t.to("cuda", non_blocking=True), keep_host_copy=True, pack_pinned=True)
    if not cfg.gemma_cpu_ple:
        return pinned(dit)
    blocks: list[nn.Module] = resident_tail_blocks(dit, DIT_RELEASE_FOR_GEMMA_BYTES, on_device)
    if not blocks:
        log(f"fast_caption: the resident DiT blocks do not cover {DIT_RELEASE_FOR_GEMMA_BYTES / GIB:.0f} GiB, keeping the full unpinned DiT swap")
        return None
    return PartialHostSwap(pinned(nn.ModuleList(blocks)), HostSwap(dit, on_device=on_device), name="dit", min_free_bytes=GEMMA_MIN_FREE_VRAM_BYTES)


def adapt_fast_caption(app: Any, models: Path, memory: MemoryManager, cfg: FastConfig) -> None:
    from viewnext_rerun.runtime.fast_caption import FastGemmaCaptioner, FastRef2VAEncoder
    from viewnext_rerun.runtime.text_encoder import LocalTextEncoder

    if (swap := caption_dit_swap(app.NVS.pipe.dit, cfg)) is not None:
        memory.register("dit", swap)
    cap = FastGemmaCaptioner(models / "gemma-4-E4B-it", keep_resident=False, pinned_swap=cfg.pinned_swap, cpu_per_layer_table=cfg.gemma_cpu_ple)
    enc = FastRef2VAEncoder(models / "MiniMax-H3" / "Ref2VA")
    if cfg.preload_caption:
        cap.ensure_loaded()
        enc.ensure_loaded()
    app._embedding = LocalTextEncoder(memory=memory, caption=lambda imgs: cap(imgs), encode=lambda txt: enc(txt), cache_get=app._cache_get, cache_put=app._cache_put, fallback=(app.EMBEDDINGS["scene"], app.DEFAULT_PROMPT), caption_view=app._caption_view, encode_beside_dit=True)
