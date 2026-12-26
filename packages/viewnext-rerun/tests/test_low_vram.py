"""Unit tests for the bit-exact low-VRAM runtime pieces (on-demand swaps, chunked SwiGLU MLP, low-VRAM route)."""

from typing import Any

import pytest
import torch
import torch.nn.functional as F

from viewnext_rerun.apis.serve import ServeConfig
from viewnext_rerun.runtime.low_vram import LowVramDiTSwap, install_low_vram_attention, install_low_vram_mlp, quantize_dit_blocks_mxfp8
from viewnext_rerun.runtime.memory import GIB, OnDemandGpu, pack_block_slabs, slot_tensor, tensor_slots
from viewnext_rerun.runtime.placement import OFFLOAD_BUDGET_BYTES, resolve_route


class _FakeMLP(torch.nn.Module):
    def __init__(self, hidden: int = 32, ffn: int = 64) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(hidden, ffn * 2, bias=False)
        self.fc2 = torch.nn.Linear(ffn, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        gate, up = hidden.chunk(2, dim=-1)
        return self.fc2(F.silu(gate) * up)


class _FakeBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = _FakeMLP()


class _FakeDiT(torch.nn.Module):
    def __init__(self, num_blocks: int = 2) -> None:
        super().__init__()
        self.block_list: list[_FakeBlock] = [_FakeBlock() for _ in range(num_blocks)]
        self.blocks = torch.nn.ModuleList(self.block_list)


def test_on_demand_gpu_is_reentrant_and_runs_offload_callback() -> None:
    module = torch.nn.Linear(8, 8)
    expected = module.weight.detach().clone()
    restores: list[int] = []
    offload_callbacks: list[int] = []
    on_dev: list[bool] = [True]

    def to_device(t: torch.Tensor) -> torch.Tensor:
        restores.append(1)
        on_dev[0] = True
        return t.clone()

    def on_offload() -> None:
        on_dev[0] = False
        offload_callbacks.append(1)

    guard = OnDemandGpu(
        module,
        on_device=lambda _t: True,
        to_device=to_device,
        on_offload=on_offload,
        pack_pinned=True,
    )
    assert len(offload_callbacks) == 1
    with guard.on_gpu():
        assert len(restores) == 2  # weight + bias once
        with guard.on_gpu():
            assert len(restores) == 2  # reentrant: no second restore
        assert len(offload_callbacks) == 1  # inner exit does not offload
    assert len(offload_callbacks) == 2
    assert torch.equal(module.weight.detach(), expected)


def test_on_demand_gpu_offloads_even_when_body_raises() -> None:
    module = torch.nn.Linear(4, 4, bias=False)
    offloads: list[int] = []
    guard = OnDemandGpu(module, on_device=lambda _t: True, to_device=lambda t: t.clone(), on_offload=lambda: offloads.append(1))
    assert len(offloads) == 1
    with pytest.raises(RuntimeError, match="boom"), guard.on_gpu():
        raise RuntimeError("boom")
    assert len(offloads) == 2


def test_on_demand_gpu_rolls_back_partial_restore_and_recovers() -> None:
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=False),
        torch.nn.Linear(4, 4, bias=False),
    )
    fail: list[bool] = [True]
    device_ptrs: set[int] = set()
    offloads: list[int] = []

    def to_device(t: torch.Tensor) -> torch.Tensor:
        if fail[0] and len(device_ptrs) == 1:
            raise RuntimeError("CUDA out of memory")
        copy: torch.Tensor = t.detach().clone()
        device_ptrs.add(copy.data_ptr())
        return copy

    guard = OnDemandGpu(module, on_device=lambda _t: True, to_device=to_device, on_offload=lambda: offloads.append(1))
    host_ptrs: set[int] = {p.data_ptr() for p in module.parameters()}
    assert len(offloads) == 1

    with pytest.raises(RuntimeError, match="out of memory"), guard.on_gpu():
        pytest.fail("body must not run when restore fails")

    assert {p.data_ptr() for p in module.parameters()} == host_ptrs
    assert len(offloads) == 2

    fail[0] = False
    with guard.on_gpu():
        assert all(p.data_ptr() in device_ptrs for p in module.parameters())
    assert {p.data_ptr() for p in module.parameters()} == host_ptrs
    assert len(offloads) == 3


def test_low_vram_mlp_matches_reference_bit_for_bit() -> None:
    torch.manual_seed(0)
    dit = _FakeDiT(num_blocks=2)
    dit.to(torch.bfloat16)
    inputs: list[torch.Tensor] = [
        torch.randn(10, 32, dtype=torch.bfloat16),
        torch.randn(5760, 32, dtype=torch.bfloat16),
    ]
    with torch.no_grad():
        refs: list[torch.Tensor] = [dit.block_list[0].mlp(x).clone() for x in inputs]

    patched: int = install_low_vram_mlp(dit)
    assert patched == 2
    with torch.no_grad():
        for x, ref in zip(inputs, refs, strict=True):
            assert torch.equal(dit.block_list[0].mlp(x), ref)


@pytest.mark.integration
def test_low_vram_mlp_matches_reference_bit_for_bit_on_cuda_at_real_h3_shapes() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    torch.manual_seed(0)
    block: Any = torch.nn.Module()
    block.mlp = _FakeMLP(hidden=5376, ffn=14336).to(device="cuda", dtype=torch.bfloat16)
    dit: Any = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList([block])

    # At 5760, 8064 and 17472 rows, 4096-token chunking gives a different BF16 result on an RTX 5090.
    row_counts: tuple[int, ...] = (5760, 8064, 10112, 17472, 22208)
    inputs: list[torch.Tensor] = [torch.randn(rows, 5376, device="cuda", dtype=torch.bfloat16) for rows in row_counts]
    with torch.no_grad():
        refs: list[torch.Tensor] = [block.mlp(x).clone() for x in inputs]

    assert install_low_vram_mlp(dit) == 1
    with torch.no_grad():
        for rows, x, ref in zip(row_counts, inputs, refs, strict=True):
            assert torch.equal(block.mlp(x), ref), f"MLP output differed at {rows} rows"


def test_bf16_low_vram_route_is_selectable_and_defaults_to_zero_offload_budget() -> None:
    assert resolve_route("bf16-low-vram", 32 * GIB, (12, 0)) == "bf16-low-vram"
    with pytest.raises(ValueError, match="compute capability 12.0"):
        resolve_route("bf16-low-vram", 24 * GIB, (8, 9))

    cfg_default = ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": "bf16-low-vram"}, 32 * GIB, (12, 0))
    assert cfg_default.route == "bf16-low-vram" and cfg_default.offload_budget_bytes == 0

    cfg_override = ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": "bf16-low-vram", "VIEWNEXT_OFFLOAD_GIB": "8"}, 32 * GIB, (12, 0))
    assert cfg_override.offload_budget_bytes == 8 * GIB

    cfg_fast = ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": "bf16-fast"}, 32 * GIB, (12, 0))
    assert cfg_fast.offload_budget_bytes == OFFLOAD_BUDGET_BYTES


def test_low_vram_dit_swap_releases_streamer_and_inner_swap() -> None:
    events: list[str] = []

    class FakeStreamer:
        def release_buffers(self) -> None:
            events.append("release_buffers")

    class FakeSwap:
        def release(self) -> None:
            events.append("release_inner")

        def restore(self) -> None:
            events.append("restore_inner")

    streamer: Any = FakeStreamer()
    swap = LowVramDiTSwap(streamer=streamer, inner=FakeSwap())
    swap.release()
    assert events == ["release_buffers", "release_inner"]
    swap.restore()
    assert events == ["release_buffers", "release_inner", "restore_inner"]


def test_low_vram_attention_matches_minimax_h3_attention_bit_for_bit() -> None:
    from diffsynth.models.minimax_h3_dit import MiniMaxH3Attention

    torch.manual_seed(0)
    attn = MiniMaxH3Attention(hidden_size=64, num_attention_heads=2, attention_head_dim=32, qk_norm_eps=1e-5).to(torch.bfloat16)
    block: Any = torch.nn.Module()
    block.attn = attn
    dit: Any = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList([block])

    x = torch.randn(20, 64, dtype=torch.bfloat16)
    freqs = torch.randn(20, 24, dtype=torch.float32)
    cu = torch.tensor([0, 16, 20], dtype=torch.int32)
    with torch.no_grad():
        ref = attn(x, rope_freqs=freqs, cu_seqlens=cu, max_seqlen=16).clone()

    patched: int = install_low_vram_attention(dit)
    assert patched == 1
    with torch.no_grad():
        got = attn(x, rope_freqs=freqs, cu_seqlens=cu, max_seqlen=16)
    assert torch.equal(got, ref)


def test_quantize_dit_blocks_mxfp8_and_pack_slabs_roundtrip() -> None:
    from diffsynth.models.minimax_h3_dit import MiniMaxH3Attention
    from trtkit.mxfp8 import Mxfp8Linear

    torch.manual_seed(0)
    blocks: list[Any] = []
    for _ in range(2):
        blk: Any = torch.nn.Module()
        blk.attn = MiniMaxH3Attention(hidden_size=64, num_attention_heads=2, attention_head_dim=32, qk_norm_eps=1e-5).to(torch.bfloat16)
        blk.mlp = _FakeMLP(hidden=64, ffn=64).to(torch.bfloat16)
        blocks.append(blk)
    dit: Any = torch.nn.Module()
    dit.blocks = torch.nn.ModuleList(blocks)

    x = torch.randn(20, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_mlp = blocks[0].mlp(x).clone()

    count: int = quantize_dit_blocks_mxfp8(dit, torch.device("cpu"))
    assert count == 8
    assert isinstance(blocks[0].attn.qkv_proj, Mxfp8Linear)
    assert isinstance(blocks[0].attn.out_proj, Mxfp8Linear)
    assert isinstance(blocks[0].mlp.fc1, Mxfp8Linear)
    assert isinstance(blocks[0].mlp.fc2, Mxfp8Linear)

    # Verify PackedBlockSlabs handles float8_e4m3fn + float8_e8m0fnu buffers cleanly
    packed = pack_block_slabs([[slot_tensor(o, n, p) for o, n, p in tensor_slots(b)] for b in blocks])
    assert len(packed.slabs) == 2 and packed.slab_bytes > 0

    install_low_vram_mlp(dit)
    with torch.no_grad():
        got_mlp = blocks[0].mlp(x)
    rel_err: float = float((got_mlp.float() - ref_mlp.float()).norm() / ref_mlp.float().norm())
    assert rel_err < 0.12

    assert resolve_route("mxfp8-low-vram", 32 * GIB, (12, 0)) == "mxfp8-low-vram"
    cfg = ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": "mxfp8-low-vram"}, 32 * GIB, (12, 0))
    assert cfg.route == "mxfp8-low-vram" and cfg.offload_budget_bytes == 0
