"""`FastConfig.from_env`: the fast-route switches read from `VIEWNEXT_*` variables."""

from pathlib import Path

import pytest

from viewnext_rerun.runtime.fast_route import FastConfig

SWITCHES: tuple[str, ...] = (
    "VIEWNEXT_VAE_QUANT", "VIEWNEXT_VAE_ATTENTION", "VIEWNEXT_VAE_RESIDENT", "VIEWNEXT_VAE_MAX_BATCH", "VIEWNEXT_VAE_TILE_OVERLAP", "VIEWNEXT_VAE_IMAGE_REPEAT",
    "VIEWNEXT_VAE_IMAGE_FRAME", "VIEWNEXT_FAST_CAPTION", "VIEWNEXT_FAST_POSTPROCESS", "VIEWNEXT_CACHE_DIR", "VIEWNEXT_STEP_CACHE", "VIEWNEXT_PINNED_SWAP",
    "VIEWNEXT_GEMMA_CPU_PLE", "VIEWNEXT_PRELOAD_CAPTION",
)


@pytest.fixture(autouse=True)
def no_switches(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in SWITCHES:
        monkeypatch.delenv(name, raising=False)


def test_an_empty_environment_gives_the_defaults() -> None:
    assert FastConfig.from_env("bf16-fast") == FastConfig()
    assert FastConfig() == FastConfig(
        route="bf16-fast", vae_quant="mxfp8", vae_attention="sage", vae_resident=True, vae_max_batch=8, vae_tile_overlap=32, vae_image_repeat=4, vae_image_frame=3,
        fast_caption=True, fast_postprocess=True, cache_dir=None, step_cache=True, pinned_swap=True, gemma_cpu_ple=True, preload_caption=False,
    )


def test_every_switch_is_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    values: dict[str, str] = {
        "VIEWNEXT_VAE_QUANT": "bf16", "VIEWNEXT_VAE_ATTENTION": "sdpa", "VIEWNEXT_VAE_RESIDENT": "0", "VIEWNEXT_VAE_MAX_BATCH": "2", "VIEWNEXT_VAE_TILE_OVERLAP": "16",
        "VIEWNEXT_VAE_IMAGE_REPEAT": "1", "VIEWNEXT_VAE_IMAGE_FRAME": "0", "VIEWNEXT_FAST_CAPTION": "0", "VIEWNEXT_FAST_POSTPROCESS": "0", "VIEWNEXT_CACHE_DIR": str(tmp_path),
        "VIEWNEXT_STEP_CACHE": "0", "VIEWNEXT_PINNED_SWAP": "0", "VIEWNEXT_GEMMA_CPU_PLE": "0", "VIEWNEXT_PRELOAD_CAPTION": "1",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    assert FastConfig.from_env("bf16-fast") == FastConfig(
        route="bf16-fast", vae_quant="bf16", vae_attention="sdpa", vae_resident=False, vae_max_batch=2, vae_tile_overlap=16, vae_image_repeat=1, vae_image_frame=0,
        fast_caption=False, fast_postprocess=False, cache_dir=tmp_path, step_cache=False, pinned_swap=False, gemma_cpu_ple=False, preload_caption=True,
    )


def test_an_empty_optional_number_means_the_upstream_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIEWNEXT_VAE_TILE_OVERLAP", "")
    assert FastConfig.from_env("bf16-fast").vae_tile_overlap is None


@pytest.mark.parametrize(("name", "value"), [("VIEWNEXT_VAE_QUANT", "int4"), ("VIEWNEXT_VAE_ATTENTION", "flash"), ("VIEWNEXT_STEP_CACHE", "yes"), ("VIEWNEXT_FAST_CAPTION", "true")])
def test_a_bad_value_fails_at_start(monkeypatch: pytest.MonkeyPatch, name: str, value: str) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        FastConfig.from_env("bf16-fast")


def test_a_route_that_is_not_fast_fails() -> None:
    with pytest.raises(ValueError, match="bf16-offload"):
        FastConfig.from_env("bf16-offload")
