"""CPU numerical equivalence tests for `fast_vae` batched tiled decode and single-frame trim."""

from __future__ import annotations

import torch
from diffsynth.models.minimax_h3_video_vae import MiniMaxH3VideoVAE, ViT3DDecoder
from diffsynth.pipelines.minimax_h3_nvs import decode_image_latent

from viewnext_rerun.kernels.fast_vae import (
    _batched_decode_temporal_streaming,
    batched_tiled_decode,
    decode_image_latents_batched,
    install_fast_vae_attention,
)


def _tiny_vae() -> MiniMaxH3VideoVAE:
    """Small synthetic MiniMaxH3VideoVAE with a 2-layer ViT3DDecoder for fast CPU equivalence tests."""
    torch.manual_seed(0)
    vae = MiniMaxH3VideoVAE(
        ch=32,
        ch_mult=(1, 1, 1, 1),
        space_down=(2, 2, 2, 2),
        time_down=(1, 2, 2, 1),
        num_res_blocks=1,
        tile_size=32,
        tile_overlap_min=16,
    )
    vae.decoder = ViT3DDecoder(
        patch_size=16,
        patch_size_t=4,
        in_channels=24,
        out_channels=3,
        num_layers=1,
        heads=1,
        dim_head=64,
        norm_affine=True,
        qk_norm_type="rms_norm",
        qk_norm_affine=False,
        rope_theta=100.0,
        rope_dim_ratio=0.75,
        num_register_tokens=4,
    )
    vae.eval()
    return vae


def test_batched_tiled_decode_matches_sequential() -> None:
    vae = _tiny_vae()
    z = torch.randn(1, 24, 2, 3, 4)
    with torch.no_grad():
        ref = vae.tiled_decode(z)
        fast = batched_tiled_decode(vae, z, max_batch=3)
    assert fast.shape == ref.shape
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-4)


def test_decode_image_latents_batched_matches_per_view_decode() -> None:
    vae = _tiny_vae()
    install_fast_vae_attention(vae, mode="sdpa")
    latents = torch.randn(1, 24, 3, 3, 4)
    with torch.no_grad():
        refs = [
            decode_image_latent(vae, latents[:, :, i : i + 1], tiled=True, tile_size=32, tile_overlap=16)
            for i in range(3)
        ]
        ref = torch.cat(refs, dim=0)
        fast = decode_image_latents_batched(vae, latents, tiled=True, tile_size=32, tile_overlap=16, max_batch=4)
    assert fast.shape == ref.shape
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-4)


def test_batched_decode_temporal_matches_streaming() -> None:
    vae = _tiny_vae()
    z = torch.randn(1, 24, 12, 3, 4)
    vae.tile_size, vae.tile_overlap_min = 32, 16
    with torch.no_grad():
        pseudo_total = z.shape[2] + vae.token_drop
        pad_tokens = (vae.tokens_chunk_size - pseudo_total % vae.tokens_chunk_size) % vae.tokens_chunk_size
        pseudo_total += pad_tokens
        num_chunks = pseudo_total // vae.tokens_chunk_size - int(vae.token_drop > 0)
        z_pad = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2) if pad_tokens > 0 else z
        ref = vae._decode_temporal_streaming(z_pad, num_chunks, pad_tokens)
        fast = _batched_decode_temporal_streaming(vae, z_pad, num_chunks, pad_tokens, max_batch=4)
    assert ref is not None
    assert fast.shape == ref.shape
    assert torch.allclose(fast, ref, atol=1e-5, rtol=1e-4)
