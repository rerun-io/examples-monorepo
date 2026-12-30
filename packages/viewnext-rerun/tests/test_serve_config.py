"""`ServeConfig.from_env`: the operator switches, read once at start."""

from pathlib import Path

import pytest

from viewnext_rerun.apis.serve import ServeConfig
from viewnext_rerun.runtime.memory import GIB
from viewnext_rerun.runtime.placement import LOW_VRAM_ROUTES, OFFLOAD_BUDGET_BYTES

RTX_5090: tuple[int, tuple[int, int]] = (32 * GIB, (12, 0))


def test_the_defaults_pick_the_low_vram_route_with_zero_resident_blocks() -> None:
    assert ServeConfig.from_env({}, *RTX_5090) == ServeConfig(route="bf16-low-vram", offload_budget_bytes=0, preload_caption=False, geometry="dmap")
    assert ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": "bf16-fast"}, *RTX_5090) == ServeConfig(route="bf16-fast", offload_budget_bytes=21 * GIB, preload_caption=False, geometry="dmap")
    assert OFFLOAD_BUDGET_BYTES == 21 * GIB


def test_the_switches_are_read() -> None:
    env: dict[str, str] = {"VIEWNEXT_DIT_ROUTE": "bf16-offload", "VIEWNEXT_OFFLOAD_GIB": "16.5", "VIEWNEXT_PRELOAD_CAPTION": "1", "VIEWNEXT_GEOMETRY": "mapanything"}
    assert ServeConfig.from_env(env, *RTX_5090) == ServeConfig(route="bf16-offload", offload_budget_bytes=round(16.5 * GIB), preload_caption=True, geometry="mapanything")


def test_a_preload_value_other_than_0_or_1_fails_at_start() -> None:
    with pytest.raises(ValueError, match="VIEWNEXT_PRELOAD_CAPTION"):
        ServeConfig.from_env({"VIEWNEXT_PRELOAD_CAPTION": "yes"}, *RTX_5090)


def test_an_unknown_geometry_model_fails_at_start() -> None:
    with pytest.raises(ValueError, match="VIEWNEXT_GEOMETRY.*dmap, loopmap, mapanything.*vggt"):
        ServeConfig.from_env({"VIEWNEXT_GEOMETRY": "vggt"}, *RTX_5090)


def test_a_folder_with_local_examples_is_optional() -> None:
    assert ServeConfig.from_env({"VIEWNEXT_EXAMPLES": "/data/scenes"}, *RTX_5090).examples == Path("/data/scenes")
    assert ServeConfig.from_env({"VIEWNEXT_EXAMPLES": " "}, *RTX_5090).examples is None


@pytest.mark.parametrize("route", LOW_VRAM_ROUTES)
def test_a_low_vram_route_keeps_no_blocks_resident_unless_asked(route: str) -> None:
    config: ServeConfig = ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": route}, *RTX_5090)
    assert config.route == route and config.offload_budget_bytes == 0
    assert ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": route, "VIEWNEXT_OFFLOAD_GIB": "8"}, *RTX_5090).offload_budget_bytes == 8 * GIB
    with pytest.raises(ValueError, match="compute capability 12.0"):
        ServeConfig.from_env({"VIEWNEXT_DIT_ROUTE": route}, 24 * GIB, (8, 9))
