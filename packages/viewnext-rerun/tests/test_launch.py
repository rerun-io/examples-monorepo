"""The launcher: argv lists for the capped user units and the parsing of systemd / tailscale / ss output."""

import json
from pathlib import Path

import pytest

from viewnext_rerun.apis.launch import (
    DEFAULT_MEMORY_MAX,
    Settings,
    UnitState,
    app_argv,
    dns_name,
    find_pixi,
    is_ours,
    parse_units,
    stop_argv,
    studio_url,
    tailnet_argv,
    tailnet_port_of,
    tailnet_port_taken,
    tailnet_unit,
    watchdog_argv,
)

PROJECT: Path = Path("/home/pablo/viewnext-local")


def test_settings_forward_the_weights_data_and_route_variables_when_set() -> None:
    env: dict[str, str] = {"VIEWNEXT_MODELS": "/data/models", "VIEWNEXT_DIT_ROUTE": "fp8", "HOME": "/home/pablo"}
    assert Settings.from_env(env, PROJECT).forwarded == (("VIEWNEXT_DIT_ROUTE", "fp8"), ("VIEWNEXT_MODELS", "/data/models"))


def test_settings_forward_the_offload_budget_and_attention_switches() -> None:
    env: dict[str, str] = {"VIEWNEXT_OFFLOAD_GIB": "16", "VIEWNEXT_ATTENTION": "sage"}
    assert Settings.from_env(env, PROJECT).forwarded == (("VIEWNEXT_ATTENTION", "sage"), ("VIEWNEXT_OFFLOAD_GIB", "16"))


def test_settings_forward_every_viewnext_variable_and_nothing_else() -> None:
    env: dict[str, str] = {"VIEWNEXT_NEW_KNOB": "1", "VIEWNEXTX": "no", "PATH": "/bin", "viewnext_lower": "no"}
    assert Settings.from_env(env, PROJECT).forwarded == (("VIEWNEXT_NEW_KNOB", "1"),)


def test_the_app_unit_gets_the_forwarded_variables_with_e() -> None:
    settings: Settings = Settings.from_env({"VIEWNEXT_MODELS": "/data/models", "VIEWNEXT_DATA": "/data/outputs"}, PROJECT)
    argv: list[str] = app_argv("/home/pablo/.pixi/bin/pixi", settings)
    assert argv[argv.index("VIEWNEXT_PORT=7871") + 1 :][:4] == ["-E", "VIEWNEXT_DATA=/data/outputs", "-E", "VIEWNEXT_MODELS=/data/models"]


def test_settings_default_to_port_7871_default_mem_and_a_3072_mib_floor() -> None:
    assert Settings.from_env({}, PROJECT) == Settings(project=PROJECT, port=7871, memory_max=DEFAULT_MEMORY_MAX, floor_mib=3072)


def test_settings_read_the_viewnext_variables() -> None:
    env: dict[str, str] = {"VIEWNEXT_PORT": "7999", "VIEWNEXT_MEMORY_MAX": "64G", "VIEWNEXT_FLOOR_MIB": "4096"}
    assert Settings.from_env(env, PROJECT) == Settings(project=PROJECT, port=7999, memory_max="64G", floor_mib=4096)


SETTINGS: Settings = Settings(project=PROJECT, port=7871, memory_max="96G", floor_mib=3072)


def test_the_watchdog_runs_in_its_own_256m_unit_with_the_floor_and_the_project_log() -> None:
    assert watchdog_argv("/env/bin/python", SETTINGS) == [
        "systemd-run", "--user", "--unit=viewnext-rerun-watchdog", "-p", "MemoryMax=256M", "--collect",
        "/env/bin/python", "-m", "viewnext_rerun.watchdog", "--floor-mib", "3072", "--log", "/home/pablo/viewnext-local/logs/watchdog.log",
    ]  # fmt: skip


def test_the_app_runs_pixi_serve_in_a_capped_unit_in_the_project_with_its_log() -> None:
    assert app_argv("/home/pablo/.pixi/bin/pixi", SETTINGS) == [
        "systemd-run", "--user", "--unit=viewnext-rerun-app", "-p", "MemoryMax=96G", "-p", "MemorySwapMax=1G", "--collect",
        "--working-directory=/home/pablo/viewnext-local", "-E", "VIEWNEXT_PORT=7871", "-E", "PATH=/home/pablo/.pixi/bin:/usr/bin:/bin",
        "/usr/bin/bash", "-c", "exec /home/pablo/.pixi/bin/pixi run -e viewnext-rerun --frozen viewnext-serve > /home/pablo/viewnext-local/logs/app.log 2>&1",
    ]  # fmt: skip


def test_a_pixi_path_with_a_space_is_quoted_for_bash() -> None:
    assert app_argv("/opt/my pixi/pixi", SETTINGS)[-1] == "exec '/opt/my pixi/pixi' run -e viewnext-rerun --frozen viewnext-serve > /home/pablo/viewnext-local/logs/app.log 2>&1"


def test_pixi_is_the_one_pixi_names_in_pixi_exe() -> None:
    assert find_pixi({"PIXI_EXE": "/a/pixi"}, lambda _: "/b/pixi") == "/a/pixi"


def test_pixi_falls_back_to_the_path() -> None:
    assert find_pixi({}, lambda name: f"/b/{name}") == "/b/pixi"


def test_no_pixi_anywhere_is_an_error() -> None:
    with pytest.raises(RuntimeError, match="pixi"):
        find_pixi({}, lambda _: None)


def test_the_tailnet_unit_is_named_after_its_port_when_it_differs_from_the_app_port() -> None:
    assert tailnet_unit(7871, 7871) == "viewnext-rerun-tailnet"
    assert tailnet_unit(7871, 7860) == "viewnext-rerun-tailnet-7860"


def test_the_tailnet_serve_is_a_foreground_tailscale_serve_in_a_256m_unit() -> None:
    assert tailnet_argv("/usr/bin/tailscale", "viewnext-rerun-tailnet-7860", 7860, 7871) == [
        "systemd-run", "--user", "--unit=viewnext-rerun-tailnet-7860", "-p", "MemoryMax=256M", "--collect",
        "/usr/bin/tailscale", "serve", "--https=7860", "http://127.0.0.1:7871",
    ]  # fmt: skip


SERVE_STATUS: str = """https://dgx-spark.ilish-ruler.ts.net:8443 (tailnet only)
|-- / proxy http://127.0.0.1:9000
"""


def test_a_port_in_tailscale_serve_status_is_taken() -> None:
    assert tailnet_port_taken(SERVE_STATUS, "", 8443)
    assert not tailnet_port_taken(SERVE_STATUS, "", 7860)
    assert not tailnet_port_taken(SERVE_STATUS, "", 844)


def test_a_foreground_serve_shows_only_as_a_tailscale0_listener() -> None:
    ss: str = "LISTEN 0      4096   100.64.1.2%tailscale0:7860       0.0.0.0:*\n"
    assert tailnet_port_taken("", ss, 7860)
    assert not tailnet_port_taken("", "LISTEN 0 2048 127.0.0.1:7860 0.0.0.0:*\n", 7860)


def test_the_dns_name_comes_from_tailscale_status_without_the_trailing_dot() -> None:
    status: str = json.dumps({"Self": {"DNSName": "dgx-spark.ilish-ruler.ts.net.", "HostName": "dgx-spark"}})
    assert dns_name(status) == "dgx-spark.ilish-ruler.ts.net"


def test_the_studio_url() -> None:
    assert studio_url("dgx-spark.ilish-ruler.ts.net", 7860) == "https://dgx-spark.ilish-ruler.ts.net:7860/studio/"


LIST_UNITS: str = """viewnext-rerun-app.service           loaded active running /usr/bin/bash -c exec pixi run -e viewnext-rerun --frozen viewnext-serve
viewnext-rerun-tailnet-7860.service  loaded active running /usr/bin/tailscale serve --https=7860 http://127.0.0.1:7871
viewnext-rerun-watchdog.service      loaded failed failed  /env/bin/python -m viewnext_rerun.watchdog
"""


def test_list_units_output_becomes_unit_states() -> None:
    assert parse_units(LIST_UNITS) == [
        UnitState("viewnext-rerun-app", "active", "running"),
        UnitState("viewnext-rerun-tailnet-7860", "active", "running"),
        UnitState("viewnext-rerun-watchdog", "failed", "failed"),
    ]
    assert parse_units("") == []


def test_only_the_launchers_own_units_are_ours() -> None:
    for unit in ("viewnext-rerun-app", "viewnext-rerun-watchdog", "viewnext-rerun-tailnet", "viewnext-rerun-tailnet-7860"):
        assert is_ours(unit), unit
    for unit in ("viewnext-app", "viewnext-progress-publisher", "viewnext-rerun-tailnet-x", "viewnext-application", "other-app"):
        assert not is_ours(unit), unit


def test_the_tailnet_port_of_a_unit() -> None:
    assert tailnet_port_of("viewnext-rerun-tailnet", 7871) == 7871
    assert tailnet_port_of("viewnext-rerun-tailnet-7860", 7871) == 7860
    assert tailnet_port_of("viewnext-rerun-app", 7871) is None


def test_stop_takes_the_tailnet_serves_down_first_and_the_watchdog_last() -> None:
    units: list[str] = ["viewnext-rerun-app", "viewnext-rerun-tailnet-7860", "viewnext-rerun-watchdog", "viewnext-rerun-tailnet"]
    assert stop_argv(units) == [
        "systemctl", "--user", "stop", "viewnext-rerun-tailnet", "viewnext-rerun-tailnet-7860", "viewnext-rerun-app", "viewnext-rerun-watchdog"
    ]
