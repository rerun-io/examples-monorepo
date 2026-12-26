"""Bit-exact low-VRAM runtime: phase-exclusive GPU residency and chunked in-place SwiGLU MLP."""

from __future__ import annotations

import functools
from typing import Any
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from viewnext_rerun.kernels.fast_vae import install_fast_vae
from viewnext_rerun.runtime.fast_route import VAE_MAX_BATCH, VAE_TILE_OVERLAP, patch_batched_image_decode, quantize_vae_decoder
from viewnext_rerun.runtime.memory import OnDemandGpu, Swappable, empty_cache

MLP_CHUNK_TOKENS: int = 4096
"""Token chunk size for `MiniMaxH3MLP`: keeps 480p unchunked and cuts 768p 56-frame MLP activation peaks by ~2 GiB."""


def install_low_vram_mlp(dit: nn.Module, *, chunk_tokens: int = MLP_CHUNK_TOKENS) -> int:
    """Replace each DiT block's MLP forward with an in-place SwiGLU + token-chunked forward for inference.

    For token counts `<= chunk_tokens` (including all 480p renders), this runs a single unchunked `fc1`/`fc2`
    with in-place `F.silu_(gate); gate.mul_(up)` (zero extra activation buffer, bit-exact). For larger sequences
    (768p multi-view / video), it processes `chunk_tokens` rows at a time so `fc1` never materializes a multi-GiB tensor.
    Returns the number of blocks patched.
    """
    dit_any: Any = dit
    count: int = 0
    for block in dit_any.blocks:
        mlp: Any = block.mlp
        orig_forward = mlp.forward

        def low_vram_mlp_forward(
            x: torch.Tensor,
            *,
            _mlp: Any = mlp,
            _orig: Any = orig_forward,
            _chunk: int = chunk_tokens,
        ) -> torch.Tensor:
            if torch.is_grad_enabled() or x.ndim != 2:
                return _orig(x)
            tokens: int = x.shape[0]
            if tokens <= _chunk:
                hidden: torch.Tensor = _mlp.fc1(x)
                gate, up = hidden.chunk(2, dim=-1)
                F.silu(gate, inplace=True)
                gate.mul_(up)
                return _mlp.fc2(gate)
            out: torch.Tensor = torch.empty_like(x)
            for start in range(0, tokens, _chunk):
                end: int = min(start + _chunk, tokens)
                hidden = _mlp.fc1(x[start:end])
                gate, up = hidden.chunk(2, dim=-1)
                F.silu(gate, inplace=True)
                gate.mul_(up)
                out[start:end] = _mlp.fc2(gate)
            return out

        mlp.forward = low_vram_mlp_forward
        count += 1
    return count


class LowVramDiTSwap:
    """Release lazy DiT streaming slot buffers (and any resident DiT blocks) before another model uses the GPU."""

    def __init__(self, *, streamer: Any | None, inner: Swappable | None = None) -> None:
        self.streamer: Any | None = streamer
        self.inner: Swappable | None = inner

    def release(self) -> None:
        if self.streamer is not None:
            self.streamer.release_buffers()
        if self.inner is not None:
            self.inner.release()
        empty_cache(collect=False)

    def restore(self) -> None:
        if self.inner is not None:
            self.inner.restore()


def wrap_on_demand_refiner(dit: Any, device: torch.device) -> OnDemandGpu:
    """Keep `dit.token_refiner` (~1.44 GiB) in packed pinned host memory and onload only when invoked (once per render)."""
    refiner: nn.Module = dit.token_refiner
    guard: OnDemandGpu = OnDemandGpu(refiner, device=device)
    orig_forward = refiner.forward

    @functools.wraps(orig_forward)
    def refiner_forward(*args: Any, **kwargs: Any) -> Any:
        with guard.on_gpu():
            return orig_forward(*args, **kwargs)

    refiner_any: Any = refiner
    refiner_any.forward = refiner_forward
    return guard


def wrap_on_demand_lifter(lifter: Any, device: torch.device) -> OnDemandGpu:
    """Keep MoGe-2 (`lifter.model`, ~1.23 GiB) in packed pinned host memory and onload only during depth lifts."""
    guard: OnDemandGpu = OnDemandGpu(lifter.model, device=device)
    orig_lift = lifter.lift
    orig_infer = lifter.model.infer

    @functools.wraps(orig_lift)
    def guarded_lift(*args: Any, **kwargs: Any) -> Any:
        with guard.on_gpu():
            return orig_lift(*args, **kwargs)

    @functools.wraps(orig_infer)
    def guarded_infer(*args: Any, **kwargs: Any) -> Any:
        with guard.on_gpu():
            return orig_infer(*args, **kwargs)

    lifter.lift = guarded_lift
    lifter.model.infer = guarded_infer
    return guard


def _clear_encoder_caches(vae: Any) -> None:
    for mod in vae.encoder.modules():
        mod.__dict__.pop("_frame_weight", None)


def _clear_decoder_caches(vae: Any) -> None:
    vae.decoder.__dict__.pop("_fast_rope_cache", None)


def prepare_low_vram_vae(pipe: Any, device: torch.device, streamer: Any | None) -> int:
    """Quantize the VAE decoder to MXFP8, park encoder and decoder in pinned host RAM, and coordinate DiT stream slots."""
    vae: Any = pipe.video_vae
    count: int = quantize_vae_decoder(vae, device)
    install_fast_vae(vae, attention_mode="sage", max_batch=VAE_MAX_BATCH, tile_overlap_override=VAE_TILE_OVERLAP)
    patch_batched_image_decode()

    encoder_group: nn.ModuleList = nn.ModuleList([vae.encoder, vae.quant_conv])
    decoder_group: nn.ModuleList = nn.ModuleList([vae.decoder, vae.post_quant_conv])
    enc_guard: OnDemandGpu = OnDemandGpu(encoder_group, device=device, on_offload=lambda: _clear_encoder_caches(vae))
    dec_guard: OnDemandGpu = OnDemandGpu(decoder_group, device=device, on_offload=lambda: _clear_decoder_caches(vae))

    orig_encode = vae.encode_video
    orig_decode = vae.decode_video

    @functools.wraps(orig_encode)
    def guarded_encode(*args: Any, **kwargs: Any) -> Any:
        if streamer is not None:
            streamer.release_buffers()
        with enc_guard.on_gpu():
            return orig_encode(*args, **kwargs)

    @functools.wraps(orig_decode)
    def guarded_decode(*args: Any, **kwargs: Any) -> Any:
        if streamer is not None:
            streamer.release_buffers()
        with dec_guard.on_gpu():
            return orig_decode(*args, **kwargs)

    vae.encode_video = guarded_encode
    vae.decode_video = guarded_decode
    vae._decode_gpu = dec_guard.on_gpu

    def load_models_coordinated(names: Any) -> None:
        if "dit" in names:
            if streamer is not None:
                streamer.ensure_buffers()
        else:
            if streamer is not None:
                streamer.release_buffers()
            empty_cache(collect=False)

    patch.object(pipe, "load_models_to_device", load_models_coordinated).start()
    return count
