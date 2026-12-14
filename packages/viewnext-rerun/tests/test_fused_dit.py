"""Bit-exact equivalence tests for `fused_dit` RMSNorm+AdaLN, gated residual, SwiGLU, QK-norm+RoPE, and CameraBranch."""

from __future__ import annotations

import copy
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from diffsynth.models.minimax_h3_dit import (
    MiniMaxH3DiTBlock,
    _apply_rope,
    _modulate_gate,
    _modulate_scale_shift,
    set_single_sequence_attention,
)
from diffsynth.nvs.camera_branch import CameraBranch

from viewnext_rerun.kernels.attention import sdpa
from viewnext_rerun.kernels.fused_dit import (
    _camera_branch_add_,
    gated_residual_indexed_,
    install_fast_dit,
    modulate_scale_shift_exact,
    qk_norm_rope_exact,
    qkv_norm_rope_split,
    rmsnorm_adaln_indexed,
    swiglu_exact,
)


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
    assert torch.equal(got_h, ref_h)

    ref_out = _modulate_gate(x, gate, branch, idx)
    got_out = gated_residual_indexed_(x.clone(), gate, branch, idx)
    assert torch.equal(got_out, ref_out)


def test_swiglu_and_qkv_norm_rope_match_upstream_cpu() -> None:
    torch.manual_seed(1)
    s, h, d, half_rot = 16, 4, 128, 48
    hidden = torch.randn(s, 128, dtype=torch.bfloat16)
    g, u = hidden.chunk(2, dim=-1)
    assert torch.equal(swiglu_exact(hidden), F.silu(g) * u)

    qkv = torch.randn(s, h, 3, d, dtype=torch.bfloat16)
    q_norm = torch.nn.RMSNorm(d, eps=1e-5, dtype=torch.bfloat16)
    k_norm = torch.nn.RMSNorm(d, eps=1e-5, dtype=torch.bfloat16)
    half_freqs = torch.randn(s, half_rot, dtype=torch.float32)
    freqs = torch.cat((half_freqs, half_freqs), dim=-1)

    q_ref = _apply_rope(q_norm(qkv[:, :, 0, :]), freqs)
    k_ref = _apply_rope(k_norm(qkv[:, :, 1, :]), freqs)
    v_ref = qkv[:, :, 2, :]

    cos_h, sin_h = torch.cos(half_freqs).to(torch.bfloat16), torch.sin(half_freqs).to(torch.bfloat16)
    q_got, k_got = qk_norm_rope_exact(qkv, q_norm.weight, k_norm.weight, cos_h, sin_h, 1e-5)
    assert torch.equal(q_got, q_ref)
    assert torch.equal(k_got, k_ref)

    q_hnd, k_hnd, v_hnd = qkv_norm_rope_split(qkv, q_norm.weight, k_norm.weight, cos_h, sin_h, 1e-5, out_hnd=True)
    assert torch.equal(q_hnd[0].transpose(0, 1), q_ref)
    assert torch.equal(k_hnd[0].transpose(0, 1), k_ref)
    assert torch.equal(v_hnd[0].transpose(0, 1), v_ref)


def test_startup_self_check_disables_non_exact_piece_and_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    from viewnext_rerun.kernels import fused_dit

    torch.manual_seed(0)
    c, h, d, ffn = 64, 2, 128, 128
    blk: Any = MiniMaxH3DiTBlock(c, h, d, ffn, 32, 6 * c * 3, 1e-5, 1e-5).to(dtype=torch.bfloat16).eval()
    blk.camera_branch = CameraBranch(c, 2, 128, 64, 1e-5, seed=0, rank=16, dtype=torch.float32).eval()
    torch.nn.init.normal_(blk.camera_branch.out_up.weight, std=0.05)
    orig_mlp_fwd = blk.mlp.forward

    class _DummyDiT:
        blocks = [blk]

    # Deliberately break SwiGLU so the start-up self-check must reject it while keeping the exact pieces active.
    monkeypatch.setattr(fused_dit, "swiglu_exact", lambda hidden: torch.zeros(hidden.shape[0], hidden.shape[1] // 2, dtype=hidden.dtype, device=hidden.device))
    logs: list[str] = []
    active = fused_dit.install_fast_dit(
        _DummyDiT(),
        fast_camera_branch=True,
        fast_attn=True,
        fast_block=True,
        verify=True,
        verify_device=torch.device("cpu"),
        log=logs.append,
    )
    assert active["swiglu"] is False
    assert active["modulate"] is True
    assert active["gate"] is True
    assert active["qk_norm_rope"] is True
    assert active["camera_branch"] is True
    assert "forward" not in vars(blk.mlp) and blk.mlp.forward == orig_mlp_fwd
    assert any("fused_dit: swiglu is not bit-exact on this stack, using upstream" in line for line in logs)
    assert any(line.startswith("fused_dit: active=") and "swiglu" not in line and "modulate" in line for line in logs)


@pytest.mark.integration
def test_cuda_triton_kernels_bit_exact() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required for Triton bit-exactness test")
    torch.manual_seed(0)
    s, c, ffn, h, d = 512, 5376, 14336, 8, 128

    # 1. Exhaustive SwiGLU across all finite BF16 values + random production shape
    all_bits = torch.arange(65536, dtype=torch.int16, device="cuda").view(torch.bfloat16)
    g_all = all_bits[torch.isfinite(all_bits)]
    pad = (-g_all.numel()) % 1024
    if pad:
        g_all = torch.cat((g_all, torch.zeros(pad, device="cuda", dtype=torch.bfloat16)))
    u_all = torch.randn_like(g_all)
    hid_all = torch.cat((g_all, u_all)).view(1, -1)
    assert torch.equal(swiglu_exact(hid_all)[0], F.silu(g_all) * u_all)

    hidden = torch.randn(s, 2 * ffn, device="cuda", dtype=torch.bfloat16)
    g, u = hidden.chunk(2, dim=-1)
    assert torch.equal(swiglu_exact(hidden), F.silu(g) * u)

    # 2. Modulate scale/shift + gate residual
    x = torch.randn(s, c, device="cuda", dtype=torch.bfloat16)
    norm = torch.nn.RMSNorm(c, eps=1e-5, device="cuda", dtype=torch.bfloat16)
    shift = torch.randn(6, c, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(6, c, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(6, c, device="cuda", dtype=torch.bfloat16)
    other = torch.randn(s, c, device="cuda", dtype=torch.bfloat16)
    idx = torch.randint(0, 6, (s,), device="cuda", dtype=torch.long)

    ref_mod = _modulate_scale_shift(norm(x), shift, scale, idx)
    assert torch.equal(modulate_scale_shift_exact(norm(x), shift, scale, idx), ref_mod)
    assert torch.equal(rmsnorm_adaln_indexed(x, norm.weight, shift, scale, idx, 1e-5), ref_mod)
    assert torch.equal(gated_residual_indexed_(x, gate, other, idx), _modulate_gate(x, gate, other, idx))

    # 3. Fused QK-norm + RoPE (with alignment tail)
    qkv = torch.randn(s, h, 3, d, device="cuda", dtype=torch.bfloat16)
    q_norm = torch.nn.RMSNorm(d, eps=1e-5, device="cuda", dtype=torch.bfloat16)
    k_norm = torch.nn.RMSNorm(d, eps=1e-5, device="cuda", dtype=torch.bfloat16)
    half_freqs = torch.randn(s, 48, device="cuda", dtype=torch.float32)
    freqs = torch.cat((half_freqs, half_freqs), dim=-1)
    cos_h, sin_h = torch.cos(half_freqs).to(torch.bfloat16).contiguous(), torch.sin(half_freqs).to(torch.bfloat16).contiguous()
    q_ref = _apply_rope(q_norm(qkv[:, :, 0, :]), freqs)
    k_ref = _apply_rope(k_norm(qkv[:, :, 1, :]), freqs)
    max_seqlen = s - 20
    q_got, k_got = qk_norm_rope_exact(qkv, q_norm.weight, k_norm.weight, cos_h, sin_h, 1e-5, num_tokens=max_seqlen)
    assert torch.equal(q_got, q_ref[:max_seqlen])
    assert torch.equal(k_got, k_ref[:max_seqlen])

    # 4. CameraBranch + full MiniMaxH3DiTBlock bit-exactness with empty alignment tail (cu.numel() == 3)
    set_single_sequence_attention("sdpa", attend=sdpa)
    blk_ref: Any = MiniMaxH3DiTBlock(c, h, d, 512, 256, 6 * c * 3, 1e-5, 1e-5).to(device="cuda", dtype=torch.bfloat16).eval()
    blk_ref.camera_branch = CameraBranch(c, 8, 128, 64, 1e-5, seed=0, rank=128, device="cuda", dtype=torch.float32).eval()
    torch.nn.init.normal_(blk_ref.camera_branch.out_up.weight, std=0.05)

    blk_fast: Any = copy.deepcopy(blk_ref).eval()

    class _DummyDiT:
        blocks = [blk_fast]

    install_fast_dit(_DummyDiT(), fast_camera_branch=True, fast_attn=True, fast_block=True)

    count = 400
    span = (64, count)
    index = torch.arange(64, 64 + count, device="cuda", dtype=torch.long)
    cb_hf = torch.randn(count, 32, device="cuda", dtype=torch.float32)
    branch = {
        "index": index,
        "span": span,
        "local": torch.arange(count, device="cuda"),
        "cu_seqlens": torch.tensor([0, count, count], device="cuda", dtype=torch.int32),
        "max_seqlen": count,
        "freqs": torch.cat((cb_hf, cb_hf), dim=-1),
        "query": torch.randn(count, 4, 4, device="cuda", dtype=torch.float32),
        "key_value": torch.randn(count, 4, 4, device="cuda", dtype=torch.float32),
        "output": torch.randn(count, 4, 4, device="cuda", dtype=torch.float32),
    }
    t_emb = torch.randn(2, 256, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, max_seqlen, s], device="cuda", dtype=torch.int32)
    with torch.no_grad():
        # Check _camera_branch_add_ directly
        cb_ref_out = blk_ref.camera_branch(x, branch)
        cb_fast_out = x.new_zeros(x.shape)
        _camera_branch_add_(cb_fast_out, blk_ref.camera_branch, x, branch, blk_ref.camera_branch.forward)
        assert torch.equal(cb_fast_out, cb_ref_out)

        # Check full block forward
        out_ref = blk_ref(x, t_emb=t_emb, combined_indices=idx, rope_freqs=freqs, cu_seqlens=cu, max_seqlen=max_seqlen, camera_branch=branch)
        out_fast = blk_fast(x, t_emb=t_emb, combined_indices=idx, rope_freqs=freqs, cu_seqlens=cu, max_seqlen=max_seqlen, camera_branch=branch)
        assert torch.equal(out_fast, out_ref)
