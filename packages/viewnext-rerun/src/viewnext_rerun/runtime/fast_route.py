"""What the fast routes share: MXFP8 video VAE decoder, batched image decode, step cache and captions; and `bf16-fast`'s pinned DiT swap."""

from __future__ import annotations

import contextlib
import functools
import time
from collections.abc import Callable, Generator
from pathlib import Path
from typing import Any, Literal, TypeAlias, get_args
from unittest.mock import patch

import torch
import torch.nn as nn
from trtkit.on_demand import HostSwap
from trtkit.streaming import slot_tensor, tensor_slots

from viewnext_rerun.kernels.fast_vae import decode_image_latents_batched, install_fast_vae
from viewnext_rerun.kernels.quant_blackwell import quantize_linear
from viewnext_rerun.kernels.step_cache import install_step_cache
from viewnext_rerun.runtime.memory import GIB, MemoryManager, PartialHostSwap

FastRouteName: TypeAlias = Literal["bf16-fast", "bf16-low-vram", "mxfp8-low-vram"]
FAST_ROUTES: tuple[FastRouteName, ...] = get_args(FastRouteName)
# The VAE decode settings the route was measured with (SSIM >= 0.93, LPIPS <= 0.03 against bf16-offload on four scenes).
VAE_MAX_BATCH: int = 8
VAE_TILE_OVERLAP: int = 32
VAE_IMAGE_REPEAT: int = 4
VAE_IMAGE_FRAME: int = 3
# Gemma 4 E4B peaks at about 9.2 GiB of VRAM once its per-layer table stays on the CPU. Releasing 10 GiB of
# resident DiT blocks (14 of them) makes that room and keeps the pinned copy and the restore small.
DIT_RELEASE_FOR_GEMMA_BYTES: int = 10 * GIB
# Free VRAM that Gemma needs before it loads. It is 1 GiB above the release: with less than about 1 GiB free
# before a caption, the partial release is not enough and the rest of the DiT goes too.
GEMMA_MIN_FREE_VRAM_BYTES: int = DIT_RELEASE_FOR_GEMMA_BYTES + GIB


def quantize_vae_decoder(vae: Any, device: torch.device) -> int:
    """Move the VAE to `device` with the decoder's transformer linears in MXFP8. Returns how many linears changed."""
    count: int = 0
    with torch.no_grad():
        for block in vae.decoder.transformer_blocks:
            block.to(device)
            for parent, attr in ((block.attn, "to_qkv"), (block.attn, "to_out"), (block.ff, "w1"), (block.ff, "w2")):
                if isinstance((lin := getattr(parent, attr)), nn.Linear) and lin.in_features % 32 == 0 and lin.out_features % 32 == 0:
                    setattr(parent, attr, quantize_linear(lin, "mxfp8"))
                    count += 1
        vae.to(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return count


def patch_batched_image_decode() -> None:
    """Decode a render's extra views in one batched VAE call instead of one call per view."""
    from diffsynth.pipelines import minimax_h3_nvs as nvs_mod

    if getattr(nvs_mod, "_viewnext_batched_decode_patched", False):
        return
    orig_generate = nvs_mod.MiniMaxH3NVSPipeline.generate

    @torch.no_grad()
    def fast_generate(self: Any, images: Any, c2w: Any, intrinsics: Any, **kwargs: Any) -> Any:
        if len(c2w) - len(images) <= 1:
            return orig_generate(self, images, c2w, intrinsics, **kwargs)
        captured: list[torch.Tensor] = []
        decode_kwargs: dict[str, Any] = {}

        def capture(_vae: Any, latents: torch.Tensor, **kw: Any) -> torch.Tensor:
            captured.append(latents)
            decode_kwargs.update(kw)
            return latents

        orig_img = self.pipe.vae_output_to_image
        # This swaps a module global for the length of one render. Renders run one at a time under the "dit" lock.
        with patch.object(nvs_mod, "decode_image_latent", capture), patch.object(self.pipe, "vae_output_to_image", lambda px, **_kw: px):
            raw = orig_generate(self, images, c2w, intrinsics, **kwargs)
        if not captured:
            return raw
        vae = self.pipe.video_vae
        self.pipe.load_models_to_device(["video_vae"])
        decode_kwargs["tile_overlap"] = VAE_TILE_OVERLAP
        with getattr(vae, "_decode_timer", contextlib.nullcontext)(), getattr(vae, "_decode_gpu", contextlib.nullcontext)():
            px = decode_image_latents_batched(vae, torch.cat(captured, dim=2), max_batch=VAE_MAX_BATCH, image_repeat=VAE_IMAGE_REPEAT, image_frame_index=VAE_IMAGE_FRAME, **decode_kwargs)
        self.pipe.load_models_to_device([])
        return list(raw[: len(images)]) + [orig_img(px[i : i + 1], min_value=0, max_value=1) for i in range(px.shape[0])]

    patch.object(nvs_mod.MiniMaxH3NVSPipeline, "generate", fast_generate).start()
    nvs_mod._viewnext_batched_decode_patched = True  # type: ignore[attr-defined]


def install_mxfp8_vae(vae: Any, device: torch.device) -> int:
    """Move the video VAE to `device` with an MXFP8 decoder and the fast decode paths. Returns the quantized linear count."""
    count: int = quantize_vae_decoder(vae, device)
    install_fast_vae(vae, attention_mode="sage", max_batch=VAE_MAX_BATCH, tile_overlap_override=VAE_TILE_OVERLAP)
    patch_batched_image_decode()
    return count


def prepare_fast_vae(pipe: Any, device: torch.device) -> int:
    """`install_mxfp8_vae`, and keep the VAE resident. Returns the quantized linear count."""
    count: int = install_mxfp8_vae(pipe.video_vae, device)
    patch.object(pipe, "load_models_to_device", lambda _names: None).start()
    return count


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


def caption_dit_swap(dit: nn.Module, on_device: Callable[[torch.Tensor], bool] = lambda t: t.is_cuda, log: Callable[[str], None] = print) -> HostSwap | PartialHostSwap:
    """The DiT swap that makes room for Gemma: the resident tail blocks through a kept pinned copy, the rest only if needed."""
    blocks: list[nn.Module] = resident_tail_blocks(dit, DIT_RELEASE_FOR_GEMMA_BYTES, on_device)
    if not blocks:
        log(f"fast_caption: the resident DiT blocks do not cover {DIT_RELEASE_FOR_GEMMA_BYTES / GIB:.0f} GiB, keeping the full unpinned DiT swap")
        return HostSwap(dit)
    # The kept pinned copy assumes the block weights do not change after the first release.
    pinned: HostSwap = HostSwap(nn.ModuleList(blocks), on_device=on_device, to_device=lambda t: t.to("cuda", non_blocking=True), keep_host_copy=True, pack_pinned=True)
    return PartialHostSwap(pinned, HostSwap(dit, on_device=on_device), name="dit", min_free_bytes=GEMMA_MIN_FREE_VRAM_BYTES)


def adapt_fast_caption(app: Any, models: Path, memory: MemoryManager, *, preload: bool, quantize_gemma_mxfp8: bool = False, encode_beside_dit: bool = True) -> None:
    """Caption with the warm Gemma captioner and the streamed Ref2VA encoder, loaded on the first uncached caption."""
    from viewnext_rerun.runtime.fast_caption import FastGemmaCaptioner, FastRef2VAEncoder
    from viewnext_rerun.runtime.text_encoder import LocalTextEncoder

    cap = FastGemmaCaptioner(models / "gemma-4-E4B-it", quantize_mxfp8=quantize_gemma_mxfp8)
    enc = FastRef2VAEncoder(models / "MiniMax-H3" / "Ref2VA")
    if preload:
        cap.ensure_loaded()
        enc.ensure_loaded()
    embedding = LocalTextEncoder(
        memory=memory, caption=cap, encode=enc, cache_get=app._cache_get, cache_put=app._cache_put,
        fallback=(app.EMBEDDINGS["scene"], app.DEFAULT_PROMPT), caption_view=app._caption_view, encode_beside_dit=encode_beside_dit,
    )
    patch.object(app, "_embedding", embedding).start()
