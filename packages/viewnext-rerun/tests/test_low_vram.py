"""Unit tests for the low-VRAM runtime pieces: on-demand swaps, the DiT swap and the MXFP8 blocks. The exact maths is in test_low_vram_properties.py."""

from typing import Any

import torch

from viewnext_rerun.runtime.low_vram import LowVramDiTSwap, install_low_vram_mlp, quantize_dit_blocks_mxfp8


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
