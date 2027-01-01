"""Shared fixtures. No workspace package is imported at module level: pytest-beartype hooks imports after this file loads."""

import os

import pytest

# beartype runs under pytest only; code that cannot run under it (torch.compile) reads this and stays eager.
os.environ.setdefault("PIXI_DEV_MODE", "1")


@pytest.fixture(autouse=True)
def _no_gpu_in_unit_tests(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Unit tests stay off the shared GPU: simplecv and dataforge take CUDA whenever they see it."""
    if request.node.get_closest_marker("integration") is None and request.node.get_closest_marker("golden") is None:
        import torch

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
