"""Unit tests for the low-VRAM runtime pieces: on-demand swaps, the DiT swap and the MXFP8 blocks. The exact maths is in test_low_vram_properties.py."""

from typing import Any

import pytest
import torch

from viewnext_rerun.runtime.low_vram import LowVramDiTSwap, install_low_vram_mlp, quantize_dit_blocks_mxfp8
from viewnext_rerun.runtime.memory import OnDemandGpu


def test_on_demand_gpu_is_reentrant_and_runs_offload_callback() -> None:
    module = torch.nn.Linear(8, 8)
    expected = module.weight.detach().clone()
    restores: list[int] = []
    offload_callbacks: list[int] = []

    def to_device(t: torch.Tensor) -> torch.Tensor:
        restores.append(1)
        return t.clone()

    def on_offload() -> None:
        offload_callbacks.append(1)

    guard = OnDemandGpu(
        module,
        to_device=to_device,
        on_offload=on_offload,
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
    guard = OnDemandGpu(module, to_device=lambda t: t.clone(), on_offload=lambda: offloads.append(1))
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

    guard = OnDemandGpu(module, to_device=to_device, on_offload=lambda: offloads.append(1))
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


def test_quantize_dit_blocks_mxfp8_and_pack_slabs_roundtrip() -> None:
    from diffsynth.models.minimax_h3_dit import MiniMaxH3Attention, MiniMaxH3MLP
    from trtkit.mxfp8 import Mxfp8Linear
    from trtkit.streaming import pack_block_slabs, slot_tensor, tensor_slots

    torch.manual_seed(0)
    blocks: list[Any] = []
    for _ in range(2):
        blk: Any = torch.nn.Module()
        blk.attn = MiniMaxH3Attention(hidden_size=64, num_attention_heads=2, attention_head_dim=32, qk_norm_eps=1e-5).to(torch.bfloat16)
        blk.mlp = MiniMaxH3MLP(64, 64).to(torch.bfloat16)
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
