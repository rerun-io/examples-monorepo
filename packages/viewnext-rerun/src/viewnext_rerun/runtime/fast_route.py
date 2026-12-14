"""Blackwell accelerated execution routes (`bf16-fast` exact DiT + MXFP8 VAE + warm caption)."""

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeAlias

import torch
import torch.nn as nn

from viewnext_rerun.kernels.derived_cache import cache_key, load_quantized_dit, save_quantized_dit
from viewnext_rerun.kernels.fast_vae import VaeAttentionMode, decode_image_latents_batched, install_fast_vae
from viewnext_rerun.kernels.fused_dit import install_fast_dit
from viewnext_rerun.kernels.quant_blackwell import QuantFormat, quantize_linear
from viewnext_rerun.kernels.step_cache import install_step_cache
from viewnext_rerun.runtime.adaln import reduce_adaln
from viewnext_rerun.runtime.memory import (
    GIB,
    HostSwap,
    PartialHostSwap,
    cuda_free_bytes,
    module_bytes,
    pinned_host_copy,
    process_rss_bytes,
    select_release_modules,
    slot_tensor,
    system_available_bytes,
    tensor_slots,
)

FastRouteName: TypeAlias = Literal["bf16-fast"]
FAST_ROUTES: tuple[FastRouteName, ...] = ("bf16-fast",)
# Gemma 4 E4B peaks at ~9.2 GiB VRAM once its 5.25 GiB per-layer table stays on CPU; releasing ~10.2 GiB
# (14 resident DiT blocks) leaves ~3.6 GiB VRAM margin while keeping pinned host RAM and PCIe restore small.
DIT_RELEASE_FOR_GEMMA_BYTES: int = 10 * GIB
# Minimum free GPU VRAM required before Gemma moves onto the GPU; if partial release leaves less, overflow releases the rest of DiT.
GEMMA_MIN_FREE_VRAM_BYTES: int = 11 * GIB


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
    stream_interleave: bool = True
    fused_camera_branch: bool = True
    fused_dit_attn: bool = True
    fused_dit_block: bool = True

    @staticmethod
    def from_env(route: FastRouteName = "bf16-fast") -> FastConfig:
        oi = lambda k, d="": int(v) if (v := os.environ.get(k, d).strip()) else None  # noqa: E731
        c = os.environ.get("VIEWNEXT_CACHE_DIR", "").strip()
        return FastConfig(
            route,
            os.environ.get("VIEWNEXT_VAE_QUANT", "mxfp8"),  # type: ignore[arg-type]
            os.environ.get("VIEWNEXT_VAE_ATTENTION", "sage"),  # type: ignore[arg-type]
            os.environ.get("VIEWNEXT_VAE_RESIDENT", "1") != "0",
            int(os.environ.get("VIEWNEXT_VAE_MAX_BATCH", "8")),
            oi("VIEWNEXT_VAE_TILE_OVERLAP", "32"),
            oi("VIEWNEXT_VAE_IMAGE_REPEAT", "4"),
            oi("VIEWNEXT_VAE_IMAGE_FRAME", "3"),
            os.environ.get("VIEWNEXT_FAST_CAPTION", "1") == "1",
            os.environ.get("VIEWNEXT_FAST_POSTPROCESS", "1") != "0",
            Path(c) if c else None,
            os.environ.get("VIEWNEXT_STEP_CACHE", "1") != "0",
            os.environ.get("VIEWNEXT_STREAM_INTERLEAVE", "1") != "0",
            os.environ.get("VIEWNEXT_FUSED_CAMERA_BRANCH", "1") != "0",
            os.environ.get("VIEWNEXT_FUSED_DIT_ATTN", "1") != "0",
            os.environ.get("VIEWNEXT_FUSED_DIT_BLOCK", "1") != "0",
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


def patch_batched_image_decode(max_batch: int = 24) -> None:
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
        dfn = getattr(vae, "_fast_decode_image_batch", None)
        px = decode_image_latents_batched(vae, stk, max_batch=max_batch, **ckw) if dfn is None else dfn(stk, **ckw)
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
    plan = plan_streaming(
        len(dit.blocks),
        module_bytes(dit.blocks[-1]),
        other,
        int(offload_budget_bytes if offload_budget_bytes is not None else (OFFLOAD_BUDGET_BYTES + GIB)),
        interleave=cfg.stream_interleave,
    )
    for idx in plan.resident:
        dit.blocks[idx].to(device)
    if plan.streamed:
        streamer = BlockStreamer(dit.blocks, plan.streamed, device)
    install_fast_dit(
        dit,
        fast_camera_branch=cfg.fused_camera_branch,
        fast_attn=cfg.fused_dit_attn,
        fast_block=cfg.fused_dit_block,
        log=log,
    )
    for name, child in pipe.named_children():
        if name not in ("dit", "video_vae"):
            child.to(device)
    for name, child in nvs.named_children():
        if name != "pipe":
            child.to(device)
    vae, vae_q_count = pipe.video_vae, 0
    vae_key = cache_key(f"vae_dec:{cfg.vae_quant}", None, {"vae_quant": cfg.vae_quant, "edge": 0}, None) if cfg.cache_dir else None
    if cfg.cache_dir and vae_key and load_quantized_dit(vae.decoder, cfg.cache_dir, vae_key, device):
        vae.to(device)
        log(f"fast_route[{cfg.route}]: loaded cached VAE decoder ({cfg.vae_quant})")
    else:
        vae_q_count = quantize_vae_decoder_blackwell(vae, device, cfg.vae_quant)
        if cfg.cache_dir and vae_key and cfg.vae_quant != "bf16":
            save_quantized_dit(vae.decoder, cfg.cache_dir, vae_key, {"vae_quant": cfg.vae_quant, "edge": 0})
    install_fast_vae(vae, attention_mode=cfg.vae_attention, max_batch=cfg.vae_max_batch, tile_overlap_override=cfg.vae_tile_overlap)
    patch_batched_image_decode(max_batch=cfg.vae_max_batch)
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


def hook_vae_decode_profile(app: Any, max_batch: int = 24, *, tile_overlap_override: int | None = None, image_repeat: int | None = None, image_frame: int | None = None) -> None:
    vae = app.NVS.pipe.video_vae

    def timed_batch_decode(latents: torch.Tensor, **vk: Any) -> torch.Tensor:
        if tile_overlap_override is not None:
            vk["tile_overlap"] = tile_overlap_override
        torch.cuda.synchronize()
        t0 = time.time()
        try:
            return decode_image_latents_batched(vae, latents, max_batch=max_batch, image_repeat=image_repeat, image_frame_index=image_frame, **vk)
        finally:
            torch.cuda.synchronize()
            app.PROFILE["vae_decode_s"] = app.PROFILE.get("vae_decode_s", 0.0) + (time.time() - t0)

    vae._fast_decode_image_batch = timed_batch_decode


def with_step_cache(dit: nn.Module, function: Callable[..., Any]) -> Callable[..., Any]:
    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with install_step_cache(dit):
            return function(*args, **kwargs)

    return wrapper


def _log_host_memory_accounting(app: Any, memory: Any, cap: Any, enc: Any) -> None:
    """Log process RSS and per-owner host/pinned bytes once after the caption models are warm."""
    dit_swap: Any = memory._models.get("dit")
    dit_logical: int = dit_swap.host_bytes() if hasattr(dit_swap, "host_bytes") else 0
    dit_slab: int = dit_swap.slab_bytes() if hasattr(dit_swap, "slab_bytes") else 0
    gemma_swap: Any = cap._swap
    gemma_logical: int = gemma_swap.host_bytes() if gemma_swap is not None else 0
    gemma_slab: int = gemma_swap.slab_bytes() if gemma_swap is not None else 0
    gemma_ple: int = 0
    gemma_pageable_other: int = 0
    if cap._model is not None:
        ple = getattr(getattr(getattr(cap._model, "model", None), "language_model", None), "embed_tokens_per_layer", None)
        ple_owners: set[int] = {id(m) for m in ple.modules()} if ple is not None else set()
        seen_ptrs: set[int] = set()
        for o, n, is_p in tensor_slots(cap._model):
            t: torch.Tensor = slot_tensor(o, n, is_p)
            if t.is_cuda or t.data_ptr() in seen_ptrs:
                continue
            seen_ptrs.add(t.data_ptr())
            nb: int = t.numel() * t.element_size()
            if id(o) in ple_owners:
                gemma_ple += nb
            elif not t.is_pinned():
                gemma_pageable_other += nb
    ref2va_bytes: int = sum(t.numel() * t.element_size() for layer in enc._host for t in layer)
    streamer: Any = getattr(getattr(getattr(app, "NVS", None), "placement", None), "streamer", None)
    streamed_dit_bytes: int = (
        sum(t.numel() * t.element_size() for tensors in streamer.host.values() for t in tensors) if streamer is not None else 0
    )
    print(
        f"fast_caption: host memory accounting | VmRSS={process_rss_bytes() / GIB:.2f} GiB | "
        f"MemAvailable={system_available_bytes() / GIB:.2f} GiB | "
        f"streamed_dit={streamed_dit_bytes / GIB:.2f} GiB | "
        f"dit_kept={dit_logical / GIB:.2f} GiB (slabs {dit_slab / GIB:.2f} GiB) | "
        f"gemma_pinned={gemma_logical / GIB:.2f} GiB (slabs {gemma_slab / GIB:.2f} GiB) | "
        f"gemma_ple_cpu={gemma_ple / GIB:.2f} GiB | gemma_pageable_other={gemma_pageable_other / GIB:.2f} GiB | "
        f"ref2va_pinned={ref2va_bytes / GIB:.2f} GiB",
        flush=True,
    )


def adapt_fast_caption(app: Any, models: Path, memory: Any) -> None:
    from viewnext_rerun.runtime.fast_caption import FastGemmaCaptioner, FastRef2VAEncoder
    from viewnext_rerun.runtime.text_encoder import LocalTextEncoder

    if os.environ.get("VIEWNEXT_PINNED_SWAP", "1") != "0" and hasattr(app, "NVS") and hasattr(app.NVS, "pipe") and hasattr(app.NVS.pipe, "dit"):
        cpu_ple: bool = os.environ.get("VIEWNEXT_GEMMA_CPU_PLE", "1") != "0"
        dit: nn.Module = app.NVS.pipe.dit
        target: nn.Module = select_release_modules(dit, DIT_RELEASE_FOR_GEMMA_BYTES) if cpu_ple else dit
        primary = HostSwap(
            target,
            to_host=pinned_host_copy,
            to_device=lambda t: t.to("cuda", non_blocking=True),
            keep_host_copy=True,
            sync_on_restore=True,
            pack_pinned=True,
        )
        if target is dit:
            memory.register("dit", primary)
        else:
            overflow = HostSwap(dit, keep_host_copy=False)
            memory.register("dit", PartialHostSwap(primary, overflow, min_free_bytes=GEMMA_MIN_FREE_VRAM_BYTES, free_bytes=cuda_free_bytes))
    cap = FastGemmaCaptioner(models / "gemma-4-E4B-it", keep_resident=False)
    enc = FastRef2VAEncoder(models / "MiniMax-H3" / "Ref2VA")
    if os.environ.get("VIEWNEXT_PRELOAD_CAPTION", "0") == "1":
        cap.ensure_loaded()
        enc.ensure_loaded()
    reported: list[bool] = [False]

    def encode_and_account(txt: str) -> torch.Tensor:
        out: torch.Tensor = enc(txt)
        if not reported[0]:
            reported[0] = True
            _log_host_memory_accounting(app, memory, cap, enc)
        return out

    app._embedding = LocalTextEncoder(memory=memory, caption=lambda imgs: cap(imgs), encode=encode_and_account, cache_get=app._cache_get, cache_put=app._cache_put, fallback=(app.EMBEDDINGS["scene"], app.DEFAULT_PROMPT), caption_view=app._caption_view, encode_beside_dit=True)
