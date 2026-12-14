"""Accelerated MiniMax-H3 Video VAE decode (batched tiling, single-frame trim, fast attention)."""

from __future__ import annotations

from typing import Any, Literal

import torch
import torch.nn.functional as F
from diffsynth.models.minimax_h3_video_vae import (
    _VIDEO_LATENTS_MEAN,
    _VIDEO_LATENTS_STD,
    MiniMaxH3VideoVAE,
    _pack_tensors_3d,
    _unpack_tensors_3d,
    apply_rotary_pos_emb,
    cache_frame_weights,
    create_token_ids,
    set_single_frame_conv2d,
)

from viewnext_rerun.kernels.quant_blackwell import Mxfp8Linear, swiglu_quant_mxfp8_triton

try:
    import triton
    import triton.language as tl

    _HAS_TRITON: bool = True
except ImportError:
    triton: Any = None
    tl: Any = None
    _HAS_TRITON = False

VaeAttentionMode = Literal["sdpa", "cudnn", "sage"]

if _HAS_TRITON:

    @triton.jit
    def _vae_qkv_norm_rope_split_kernel(qkv_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr, v_out_ptr, eps, S, H: tl.constexpr, D: tl.constexpr, HALF_ROT: tl.constexpr):
        pid = tl.program_id(0).to(tl.int64)
        bs, head, s_idx = pid // H, pid % H, (pid // H) % S
        base, out_base, d_offs, rot_i = (bs * H + head) * (3 * D), (bs * H + head) * D, tl.arange(0, D), tl.arange(0, 32)
        q_raw, k_raw = tl.load(qkv_ptr + base + d_offs).to(tl.float32), tl.load(qkv_ptr + base + D + d_offs).to(tl.float32)
        q_rstd, k_rstd = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / D + eps), tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / D + eps)
        tl.store(v_out_ptr + out_base + d_offs, tl.load(qkv_ptr + base + 2 * D + d_offs))
        tl.store(q_out_ptr + out_base + d_offs, (q_raw * q_rstd).to(tl.bfloat16), mask=d_offs >= 2 * HALF_ROT)
        tl.store(k_out_ptr + out_base + d_offs, (k_raw * k_rstd).to(tl.bfloat16), mask=d_offs >= 2 * HALF_ROT)
        rmask = rot_i < HALF_ROT
        c, sn = tl.load(cos_ptr + s_idx * HALF_ROT + rot_i, mask=rmask, other=1.0).to(tl.float32), tl.load(sin_ptr + s_idx * HALF_ROT + rot_i, mask=rmask, other=0.0).to(tl.float32)
        q1, q2 = (tl.load(qkv_ptr + base + rot_i, mask=rmask, other=0.0).to(tl.float32) * q_rstd).to(tl.bfloat16).to(tl.float32), (tl.load(qkv_ptr + base + HALF_ROT + rot_i, mask=rmask, other=0.0).to(tl.float32) * q_rstd).to(tl.bfloat16).to(tl.float32)
        k1, k2 = (tl.load(qkv_ptr + base + D + rot_i, mask=rmask, other=0.0).to(tl.float32) * k_rstd).to(tl.bfloat16).to(tl.float32), (tl.load(qkv_ptr + base + D + HALF_ROT + rot_i, mask=rmask, other=0.0).to(tl.float32) * k_rstd).to(tl.bfloat16).to(tl.float32)
        tl.store(q_out_ptr + out_base + rot_i, (q1 * c - q2 * sn).to(tl.bfloat16), mask=rmask)
        tl.store(q_out_ptr + out_base + HALF_ROT + rot_i, (q2 * c + q1 * sn).to(tl.bfloat16), mask=rmask)
        tl.store(k_out_ptr + out_base + rot_i, (k1 * c - k2 * sn).to(tl.bfloat16), mask=rmask)
        tl.store(k_out_ptr + out_base + HALF_ROT + rot_i, (k2 * c + k1 * sn).to(tl.bfloat16), mask=rmask)

    @triton.jit
    def _vae_scale_res_rmsnorm_kernel(x_ptr, branch_ptr, scale_ptr, w_ptr, x_out_ptr, norm_out_ptr, eps, N_COLS: tl.constexpr, BLOCK: tl.constexpr):
        row, cols = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK)
        mask = cols < N_COLS
        h = (tl.load(x_ptr + row * N_COLS + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(branch_ptr + row * N_COLS + cols, mask=mask, other=0.0).to(tl.float32) * tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16)
        tl.store(x_out_ptr + row * N_COLS + cols, h, mask=mask)
        hf = h.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(hf * hf, axis=0) / N_COLS + eps)
        tl.store(norm_out_ptr + row * N_COLS + cols, (hf * rstd * tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _vae_scale_res_inplace_kernel(x_ptr, branch_ptr, scale_ptr, N_COLS: tl.constexpr, BLOCK: tl.constexpr):
        row, cols = tl.program_id(0).to(tl.int64), tl.arange(0, BLOCK)
        mask = cols < N_COLS
        res = tl.load(x_ptr + row * N_COLS + cols, mask=mask, other=0.0).to(tl.float32) + tl.load(branch_ptr + row * N_COLS + cols, mask=mask, other=0.0).to(tl.float32) * tl.load(scale_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(x_ptr + row * N_COLS + cols, res.to(tl.bfloat16), mask=mask)


def _decode_vit_once(decoder: Any, post_quant_conv: torch.nn.Module, z: torch.Tensor, *, only_frame_index: int | None = None) -> torch.Tensor:
    x: torch.Tensor = post_quant_conv(z)
    B, _, T, H, W = x.shape
    with torch.autocast("cuda", enabled=False):
        hidden_states: torch.Tensor = decoder.x_embedder(_pack_tensors_3d(x, 1, 1))
    num_patches: int = int(hidden_states.shape[1])
    reg = [decoder.register_tokens().expand(B, -1, -1)] if decoder.register_tokens is not None else []
    hidden_states = torch.cat([hidden_states, *reg, torch.zeros_like(hidden_states[:, 0:1, :])], dim=1)
    rope_cache: dict[tuple[int, int, int, str], tuple[torch.Tensor, torch.Tensor]] = decoder.__dict__.setdefault("_fast_rope_cache", {})
    if (rope := rope_cache.get((T, H, W, str(x.device)))) is None:
        ids = torch.cat([create_token_ids((T, H, W), x.device, torch.float32), torch.zeros(1, 1 + decoder.num_register_tokens, 3, device=x.device, dtype=torch.float32)], dim=1)
        cos, sin = decoder.pos_embed(ids)
        rope = rope_cache[(T, H, W, str(x.device))] = (cos.to(hidden_states.dtype).contiguous(), sin.to(hidden_states.dtype).contiguous())
    for block in decoder.transformer_blocks:
        hidden_states = block(hidden_states, rope)
    if only_frame_index is not None:
        pt, lf, hw = only_frame_index // decoder.patch_size_t, only_frame_index % decoder.patch_size_t, H * W
        with torch.autocast("cuda", enabled=False):
            out = decoder.proj_out(decoder.norm_out(hidden_states[:, pt * hw : (pt + 1) * hw]))
        return _unpack_tensors_3d(out, decoder.patch_size, decoder.patch_size_t, decoder.patch_size_t, H * decoder.patch_size, W * decoder.patch_size)[:, :, lf : lf + 1].contiguous()
    with torch.autocast("cuda", enabled=False):
        out = decoder.proj_out(decoder.norm_out(hidden_states))[:, :num_patches]
    return _unpack_tensors_3d(out, decoder.patch_size, decoder.patch_size_t, T * decoder.patch_size_t, H * decoder.patch_size, W * decoder.patch_size)


def decode_vit_chunked(decoder: Any, post_quant_conv: torch.nn.Module, z: torch.Tensor, *, only_frame_index: int | None = None, max_batch: int = 24) -> torch.Tensor:
    if int(z.shape[0]) <= max_batch:
        return _decode_vit_once(decoder, post_quant_conv, z, only_frame_index=only_frame_index)
    return torch.cat([_decode_vit_once(decoder, post_quant_conv, z[i : i + max_batch], only_frame_index=only_frame_index) for i in range(0, int(z.shape[0]), max_batch)], dim=0)


def batched_tiled_decode(vae: MiniMaxH3VideoVAE, z: torch.Tensor, *, only_frame_index: int | None = None, max_batch: int = 24) -> torch.Tensor:
    B, r = int(z.shape[0]), vae.vae_ratio
    yi, yl, yo = vae.split_tiles(int(z.shape[-2]) * r)
    xi, xl, xo = vae.split_tiles(int(z.shape[-1]) * r)
    im, jm = len(yi), len(xi)
    tiles = [z[..., yi[i] // r : (yi[i] + yl[i]) // r, xi[j] // r : (xi[j] + xl[j]) // r] for i in range(im) for j in range(jm)]
    dec = list(decode_vit_chunked(vae.decoder, vae.post_quant_conv, torch.cat(tiles, dim=0), only_frame_index=only_frame_index, max_batch=max_batch).split(B, dim=0))
    rows = [[dec[i * jm + j].to(z.device) for j in range(jm)] for i in range(im)]
    out_rows: list[torch.Tensor] = []
    for i, row in enumerate(rows):
        out_row: list[torch.Tensor] = []
        for j, tile in enumerate(row):
            if i > 0:
                tile = vae.blend(rows[i - 1][j], tile, yo[i - 1], dim=-2)
            if j > 0:
                tile = vae.blend(row[j - 1], tile, xo[j - 1], dim=-1)
            tile = tile[..., : -yo[i] if i < im - 1 else None, : -xo[j] if j < jm - 1 else None]
            out_row.append(tile)
        out_rows.append(torch.cat(out_row, dim=-1))
    return torch.cat(out_rows, dim=-2)


@torch.no_grad()
def decode_image_latents_batched(vae: MiniMaxH3VideoVAE, latents: torch.Tensor, *, tiled: bool = True, tile_size: int = 256, tile_overlap: int = 64, max_batch: int = 24, image_repeat: int | None = None, image_frame_index: int | None = None) -> torch.Tensor:
    if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[1] != 24:
        raise ValueError(f"expected [1, 24, V, H/16, W/16] latents, got {tuple(latents.shape)}")
    dev, dt = latents.device, latents.dtype
    mean = torch.tensor(_VIDEO_LATENTS_MEAN, device=dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = torch.tensor(_VIDEO_LATENTS_STD, device=dev, dtype=torch.float32).view(1, -1, 1, 1, 1)
    rt = vae.tokens_chunk_size if image_repeat is None else image_repeat
    fi = vae.frame_pre_padding if image_frame_index is None else image_frame_index
    z = (latents[0].permute(1, 0, 2, 3).unsqueeze(2).float() * std + mean).to(dt).repeat(1, 1, rt, 1, 1)
    if not tiled or tile_size <= 0:
        recon = decode_vit_chunked(vae.decoder, vae.post_quant_conv, z, only_frame_index=fi, max_batch=max_batch)
    else:
        vae.tile_size, vae.tile_overlap_min = tile_size, tile_overlap
        recon = batched_tiled_decode(vae, z, only_frame_index=fi, max_batch=max_batch)
    return vae.processor.revert_tensor(recon.squeeze(2).float()).to(dt)


def _batched_decode_temporal_streaming(vae: MiniMaxH3VideoVAE, z: torch.Tensor, num_chunks: int, pad_tokens: int, *, max_batch: int = 24) -> torch.Tensor:
    total_frames, pad_frames, output_frames = vae._decode_temporal_output_frame_plan(z, num_chunks, pad_tokens)
    chunk_dec, split_count = vae.tokens_chunk_size * vae.vae_ratio_t, int(vae.token_drop > 0) + 1
    slices = [z[:, :, i * vae.tokens_chunk_size : i * vae.tokens_chunk_size + vae.tokens_chunk_size + vae.token_overlap] for i in range(num_chunks)]
    decoded_chunks: list[torch.Tensor | None] = [None] * num_chunks
    by_len: dict[int, list[int]] = {}
    for idx, slc in enumerate(slices):
        by_len.setdefault(int(slc.shape[2]), []).append(idx)
    for idxs in by_len.values():
        dec_b = batched_tiled_decode(vae, torch.cat([slices[i] for i in idxs], dim=0), only_frame_index=None, max_batch=max_batch)
        for off, idx in enumerate(idxs):
            decoded_chunks[idx] = dec_b[off : off + 1]
    dec: torch.Tensor | None = None
    dec_ovlp: torch.Tensor | None = None
    write_pos = logical = dropped = 0
    for i in range(num_chunks):
        clip: torch.Tensor = decoded_chunks[i].to(z.device)  # type: ignore[union-attr]
        for j in range(split_count):
            fs = j * chunk_dec
            ch = clip[:, :, fs : min(fs + chunk_dec, clip.shape[2])][:, :, vae.frame_pre_padding :]
            if j == 0:
                if dec_ovlp is not None:
                    ch, dec_ovlp = vae.blend(dec_ovlp, ch, vae.frame_overlap, dim=-3), None
                for part in (ch,):
                    if (pf := int(part.shape[2])) > 0:
                        logical += pf
                        if dec is None:
                            dec = torch.empty(*part.shape[:2], output_frames, *part.shape[3:], dtype=part.dtype, device=part.device)
                        if (cp := min(pf, max(0, int(dec.shape[2]) - write_pos))) > 0:
                            dec[:, :, write_pos : write_pos + cp].copy_(part[:, :, :cp])
                            write_pos += cp
                        dropped += pf - cp
            else:
                dec_ovlp = ch.contiguous()
        if i == num_chunks - 1 and dec_ovlp is not None and (pf := int(dec_ovlp.shape[2])) > 0:
            logical += pf
            assert dec is not None
            if (cp := min(pf, max(0, int(dec.shape[2]) - write_pos))) > 0:
                dec[:, :, write_pos : write_pos + cp].copy_(dec_ovlp[:, :, :cp])
                write_pos += cp
            dropped += pf - cp
        decoded_chunks[i] = None
    if logical != total_frames or dropped != pad_frames or write_pos != output_frames or dec is None:
        raise RuntimeError(f"decode_temporal mismatch: {logical}/{total_frames}")
    return dec


def install_fast_vae_attention(vae: MiniMaxH3VideoVAE, mode: VaeAttentionMode = "sdpa") -> None:
    sageattn_fn: Any = __import__("sageattention").sageattn if mode == "sage" else None
    rope_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for block in vae.decoder.transformer_blocks:
        attn, ff, orig_blk = block.attn, block.ff, block.forward

        def fast_attn(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None, *, _a: Any = attn) -> torch.Tensor:
            B, S, _ = x.shape
            qkv, D = _a.to_qkv(x), int(_a.dim_head)
            H: int = int(qkv.shape[-1]) // (3 * D)
            if _HAS_TRITON and qkv.is_cuda and qkv.dtype == torch.bfloat16 and qkv.is_contiguous() and rope is not None and _a.norm_q is not None and _a.norm_q.weight is None and D == 64:
                cos, sin = rope
                if (pair := rope_cache.get(cos.data_ptr())) is None or pair[0].shape[0] != cos.shape[1]:
                    half = int(cos.shape[-1]) // 2
                    rope_cache.clear()
                    pair = rope_cache[cos.data_ptr()] = (cos[0, :, 0, :half].to(torch.float32).contiguous(), sin[0, :, 0, :half].to(torch.float32).contiguous())
                q, k, v = torch.empty((B, S, H, D), device=qkv.device, dtype=qkv.dtype), torch.empty((B, S, H, D), device=qkv.device, dtype=qkv.dtype), torch.empty((B, S, H, D), device=qkv.device, dtype=qkv.dtype)
                qkv_kernel: Any = _vae_qkv_norm_rope_split_kernel
                qkv_kernel[(B * S * H,)](qkv, pair[0], pair[1], q, k, v, float(_a.norm_q.eps), S, H=H, D=D, HALF_ROT=int(pair[0].shape[-1]), num_warps=2)
            else:
                q, k, v = torch.chunk(qkv.view(B, S, H, 3 * D), 3, dim=-1)
                q, k = (_a.norm_q(q) if _a.norm_q is not None else q), (_a.norm_k(k) if _a.norm_k is not None else k)
                if rope is not None:
                    q, k = apply_rotary_pos_emb(q, rope), apply_rotary_pos_emb(k, rope)
            out = sageattn_fn(q, k, v, tensor_layout="NHD", is_causal=False) if (sageattn_fn is not None and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)) else F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
            return _a.to_out(out.reshape(B, S, -1))

        def fast_ff(x: torch.Tensor, *, _f: Any = ff) -> torch.Tensor:
            gu = _f.w1(x)
            if _HAS_TRITON and gu.is_cuda and gu.dtype == torch.bfloat16 and isinstance(_f.w2, Mxfp8Linear):
                with torch.autocast(device_type="cuda", enabled=False):
                    return _f.w2.forward_quantized(*swiglu_quant_mxfp8_triton(gu.reshape(-1, gu.shape[-1]))).view(*x.shape[:-1], _f.w2.out_features)
            g, up = gu.chunk(2, dim=-1)
            return _f.w2(F.silu(g) * up)

        def fast_blk(x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor] | None = None, *, _b: Any = block, _o: Any = orig_blk) -> torch.Tensor:
            if not (_HAS_TRITON and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous()):
                return _o(x, rope)
            B, S, C = x.shape
            bp2 = 1 << (C - 1).bit_length()
            warps: int = 8 if bp2 <= 4096 else 16
            h_mid, h2 = torch.empty_like(x), torch.empty_like(x)
            scale_rmsnorm_kernel: Any = _vae_scale_res_rmsnorm_kernel
            scale_inplace_kernel: Any = _vae_scale_res_inplace_kernel
            scale_rmsnorm_kernel[(B * S,)](x, _b.attn(_b.norm1(x), rope).contiguous(), _b.scale1().contiguous(), _b.norm2.weight.contiguous(), h_mid, h2, float(_b.norm2.eps), N_COLS=C, BLOCK=bp2, num_warps=warps)
            scale_inplace_kernel[(B * S,)](h_mid, _b.ff(h2).contiguous(), _b.scale2().contiguous(), N_COLS=C, BLOCK=bp2, num_warps=warps)
            return h_mid

        attn_any: Any = attn
        ff_any: Any = ff
        blk_any: Any = block
        attn_any.forward, ff_any.forward, blk_any.forward = fast_attn, fast_ff, fast_blk


def install_fast_vae(vae: MiniMaxH3VideoVAE, *, attention_mode: VaeAttentionMode = "sdpa", max_batch: int = 24, single_frame_conv2d: bool = False, tile_size_override: int | None = None, tile_overlap_override: int | None = None) -> None:
    if single_frame_conv2d:
        set_single_frame_conv2d(True)
        cache_frame_weights(vae.encoder)
    install_fast_vae_attention(vae, mode=attention_mode)

    def _tiled_or_direct(z: torch.Tensor) -> torch.Tensor:
        if tile_overlap_override is not None:
            vae.tile_overlap_min = tile_overlap_override
        if tile_size_override is not None:
            if tile_size_override <= 0:
                return decode_vit_chunked(vae.decoder, vae.post_quant_conv, z, only_frame_index=None, max_batch=max_batch)
            vae.tile_size = tile_size_override
        return batched_tiled_decode(vae, z, only_frame_index=None, max_batch=max_batch)

    vae.tiled_decode = _tiled_or_direct  # type: ignore[method-assign]
    vae._decode_temporal_streaming = lambda z, n, p: _batched_decode_temporal_streaming(vae, z, n, p, max_batch=max_batch)  # type: ignore[method-assign]
