"""Unit tests for thread-safe meta-init helper and legacy checkpoint loading in GVHMR."""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")


def test_meta_init_allowing_cpu_linspace_keeps_params_meta_and_linspace_on_cpu() -> None:
    from fdanyone.motion.gvhmr import _meta_init_allowing_cpu_linspace

    with _meta_init_allowing_cpu_linspace():
        linear = torch.nn.Linear(16, 8)
        rates = [x.item() for x in torch.linspace(0.0, 0.5, 4)]
    assert linear.weight.is_meta
    assert linear.bias.is_meta
    assert len(rates) == 4 and rates[0] == 0.0 and pytest.approx(rates[-1]) == 0.5
    # Normal allocations outside the context manager stay on CPU.
    outside = torch.nn.Linear(4, 2)
    assert outside.weight.device.type == "cpu"


def test_legacy_checkpoint_loading_restores_env_on_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    from fdanyone.motion.gvhmr import _legacy_checkpoint_loading

    name = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="boom"), _legacy_checkpoint_loading():
        assert os.environ.get(name) == "1"
        raise RuntimeError("boom")
    assert name not in os.environ
