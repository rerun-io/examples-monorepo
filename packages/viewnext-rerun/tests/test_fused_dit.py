"""CPU equivalence tests for `fused_dit` RMSNorm+AdaLN, gated residual, and QK-norm+RoPE."""

from __future__ import annotations

import torch
from diffsynth.models.minimax_h3_dit import _apply_rope, _modulate_gate, _modulate_scale_shift

from viewnext_rerun.kernels.fused_dit import gated_residual_indexed_, qkv_norm_rope_split, rmsnorm_adaln_indexed


def test_rmsnorm_adaln_and_gated_residual_match_upstream() -> None:
    torch.manual_seed(0)
    s, c = 32, 64
    norm = torch.nn.RMSNorm(c, eps=1e-5, dtype=torch.bfloat16)
    x = torch.randn(s, c, dtype=torch.bfloat16)
    shift = torch.randn(6, c, dtype=torch.bfloat16)
    scale = torch.randn(6, c, dtype=torch.bfloat16)
    gate = torch.randn(6, c, dtype=torch.bfloat16)
    branch = torch.randn(s, c, dtype=torch.bfloat16)
    idx = torch.randint(0, 6, (s,), dtype=torch.long)

    ref_h = _modulate_scale_shift(norm(x), shift, scale, idx)
    got_h = rmsnorm_adaln_indexed(x, norm.weight, shift, scale, idx, 1e-5)
    assert torch.allclose(got_h.float(), ref_h.float(), atol=1e-2, rtol=1e-2)

    ref_out = _modulate_gate(x, gate, branch, idx)
    got_out = gated_residual_indexed_(x.clone(), gate, branch, idx)
    assert torch.allclose(got_out.float(), ref_out.float(), atol=1e-2, rtol=1e-2)


def test_qkv_norm_rope_split_matches_upstream() -> None:
    torch.manual_seed(1)
    s, h, d, half_rot = 16, 4, 128, 48
    qkv = torch.randn(s, h, 3, d, dtype=torch.bfloat16)
    q_norm = torch.nn.RMSNorm(d, eps=1e-5, dtype=torch.bfloat16)
    k_norm = torch.nn.RMSNorm(d, eps=1e-5, dtype=torch.bfloat16)
    half_freqs = torch.randn(s, half_rot, dtype=torch.float32)
    freqs = torch.cat((half_freqs, half_freqs), dim=-1)

    q_ref = _apply_rope(q_norm(qkv[:, :, 0, :]), freqs)
    k_ref = _apply_rope(k_norm(qkv[:, :, 1, :]), freqs)
    v_ref = qkv[:, :, 2, :]

    cos_h, sin_h = torch.cos(half_freqs), torch.sin(half_freqs)
    q_nhd, k_nhd, v_nhd = qkv_norm_rope_split(qkv, q_norm.weight, k_norm.weight, cos_h, sin_h, 1e-5, out_hnd=False)
    assert torch.allclose(q_nhd[0].float(), q_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(k_nhd[0].float(), k_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(v_nhd[0], v_ref)

    q_hnd, k_hnd, v_hnd = qkv_norm_rope_split(qkv, q_norm.weight, k_norm.weight, cos_h, sin_h, 1e-5, out_hnd=True)
    assert torch.allclose(q_hnd[0].transpose(0, 1).float(), q_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(k_hnd[0].transpose(0, 1).float(), k_ref.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(v_hnd[0].transpose(0, 1), v_ref)
