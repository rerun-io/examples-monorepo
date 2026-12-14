"""Route choice and the bf16-offload streaming plan (pure parts; the GPU parts are checked in the bake-off)."""

import pytest

from viewnext_rerun.runtime.placement import GIB, SMALL_GPU_ROUTE, plan_streaming, resolve_route


def test_auto_keeps_everything_resident_on_a_big_gpu() -> None:
    assert resolve_route("auto", 121 * GIB) == "bf16-resident"


def test_auto_takes_the_bakeoff_winner_on_a_small_gpu() -> None:
    assert resolve_route("auto", 32 * GIB) == SMALL_GPU_ROUTE == "bf16-fast"   # RTX 5090 default passing route


def test_an_explicit_route_wins() -> None:
    assert resolve_route("bf16-offload", 32 * GIB) == "bf16-offload"
    assert resolve_route("bf16-resident", 32 * GIB) == "bf16-resident"


def test_an_unknown_route_fails_loudly() -> None:
    with pytest.raises(ValueError, match="VIEWNEXT_DIT_ROUTE"):
        resolve_route("int4", 32 * GIB)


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


def test_interleaved_streaming_spreads_streamed_blocks_with_same_budget() -> None:
    plain = plan_streaming(num_blocks=50, block_bytes=10, other_bytes=10, budget_bytes=270, slots=2, interleave=False)
    inter = plan_streaming(num_blocks=50, block_bytes=10, other_bytes=10, budget_bytes=270, slots=2, interleave=True)
    assert len(plain.resident) == 24 and len(plain.streamed) == 26
    assert len(inter.resident) == 24 and len(inter.streamed) == 26
    assert inter.gpu_bytes == plain.gpu_bytes
    assert set(inter.resident) | set(inter.streamed) == set(range(50))
    assert set(inter.resident).isdisjoint(inter.streamed)
    assert inter.resident == tuple(sorted(inter.resident))
    assert inter.streamed == tuple(sorted(inter.streamed))
    # Every slot reuse (p -> p + 2) spans at least 3 block indices (at least 2 full blocks of compute overlap).
    assert min(inter.streamed[p + 2] - inter.streamed[p] for p in range(len(inter.streamed) - 2)) >= 3
