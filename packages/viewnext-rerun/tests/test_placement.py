"""Route choice and the bf16-offload streaming plan (pure parts; the golden test runs the GPU parts)."""

from types import SimpleNamespace

import pytest
import torch

from viewnext_rerun.runtime.placement import GIB, SMALL_GPU_ROUTE, attach_vae_host_copy, plan_streaming, resolve_route

BLACKWELL, ADA = (12, 0), (8, 9)


def test_auto_keeps_everything_resident_on_a_big_gpu() -> None:
    assert resolve_route("auto", 121 * GIB, (12, 1)) == "bf16-resident"


def test_auto_takes_the_bakeoff_winner_on_a_small_gpu() -> None:
    assert resolve_route("auto", 32 * GIB, BLACKWELL) == SMALL_GPU_ROUTE == "bf16-low-vram"   # RTX 5090 default passing route


def test_auto_streams_plain_bf16_on_a_small_gpu_without_mxfp8() -> None:
    assert resolve_route("auto", 24 * GIB, ADA) == "bf16-offload"


def test_an_explicit_route_wins() -> None:
    assert resolve_route("bf16-offload", 32 * GIB, BLACKWELL) == "bf16-offload"
    assert resolve_route("bf16-resident", 32 * GIB, BLACKWELL) == "bf16-resident"
    assert resolve_route("bf16-fast", 32 * GIB, BLACKWELL) == "bf16-fast"


def test_an_explicit_fast_route_fails_at_start_without_mxfp8() -> None:
    with pytest.raises(ValueError, match="compute capability 12.0"):
        resolve_route("bf16-fast", 24 * GIB, ADA)


def test_an_unknown_route_fails_loudly() -> None:
    with pytest.raises(ValueError, match="VIEWNEXT_DIT_ROUTE"):
        resolve_route("int4", 32 * GIB, BLACKWELL)


def test_everything_resident_when_it_fits() -> None:
    plan = plan_streaming(num_blocks=4, block_bytes=10, other_bytes=5, budget_bytes=45)
    assert plan.resident == (0, 1, 2, 3) and plan.streamed == () and plan.gpu_bytes == 45


def test_leading_blocks_resident_and_the_rest_streamed_in_whole_slot_cycles() -> None:
    # 100 - 10 = 90 -> 9 blocks, minus 2 slots = 7 resident; 50 - 7 = 43 streamed is odd -> 6 resident, 44 streamed
    plan = plan_streaming(num_blocks=50, block_bytes=10, other_bytes=10, budget_bytes=100, slots=2)
    assert plan.resident == tuple(range(6)) and plan.streamed == tuple(range(6, 50))
    assert len(plan.streamed) % 2 == 0
    assert plan.gpu_bytes == 10 + (6 + 2) * 10 <= 100


def test_the_real_dit_at_20_gib() -> None:
    block: int = 385_300_000 * 2 + 30_000_000   # BF16 block linears + camera branch, norms, reduced AdaLN
    plan = plan_streaming(num_blocks=50, block_bytes=block, other_bytes=2 * GIB, budget_bytes=20 * GIB)
    assert 15 <= len(plan.resident) <= 25 and plan.gpu_bytes <= 20 * GIB


def test_no_room_for_the_slots() -> None:
    with pytest.raises(MemoryError):
        plan_streaming(num_blocks=50, block_bytes=10, other_bytes=95, budget_bytes=100, slots=2)


def test_an_odd_block_count_that_cannot_stream_in_whole_slot_cycles_raises_not_a_negative_block() -> None:
    # 5 blocks, 2 slots, room for the 2 slots only: streaming 4 would need 1 resident block, streaming 5 is not a
    # multiple of the slots; the old order of checks returned block -1 (= block 4 again) as streamed.
    with pytest.raises(MemoryError):
        plan_streaming(num_blocks=5, block_bytes=10, other_bytes=0, budget_bytes=20, slots=2)
    plan = plan_streaming(num_blocks=5, block_bytes=10, other_bytes=0, budget_bytes=30, slots=2)
    assert plan.resident == (0,) and plan.streamed == (1, 2, 3, 4)


def test_plan_streaming_allows_zero_resident_blocks_when_only_slots_fit() -> None:
    plan = plan_streaming(num_blocks=6, block_bytes=10, other_bytes=5, budget_bytes=25, slots=2)
    assert plan.resident == () and plan.streamed == (0, 1, 2, 3, 4, 5) and plan.gpu_bytes == 25


def test_the_vae_waits_in_host_memory_and_drops_its_cached_weights_when_another_model_runs() -> None:
    vae = torch.nn.Conv2d(2, 2, 1)
    expected: torch.Tensor = vae.weight.detach().clone()
    loads: list[object] = []
    pipe = SimpleNamespace(load_models_to_device=loads.append)
    offload = attach_vae_host_copy(pipe, vae, torch.device("cpu"))
    waiting: int = vae.weight.data_ptr()

    pipe.load_models_to_device(["video_vae"])
    vae.__dict__["_frame_weight"] = torch.zeros(1)
    pipe.load_models_to_device(["dit"])
    assert "_frame_weight" not in vae.__dict__ and vae.weight.data_ptr() == waiting
    offload()  # a failed run may ask again
    assert torch.equal(vae.weight, expected) and loads == [["video_vae"], ["dit"]]
