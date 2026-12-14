"""Attention backend selection for H3 DiT (`sdpa` or `cudnn`; lossy DiT `sage` removed)."""

import pytest

from viewnext_rerun.kernels.attention import ATTENTIONS, install


def test_supported_dit_attentions_exclude_lossy_sage(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ATTENTIONS == ("sdpa", "cudnn")
    monkeypatch.setenv("VIEWNEXT_ATTENTION", "sdpa")
    assert install() == "sdpa"
    monkeypatch.setenv("VIEWNEXT_ATTENTION", "sage")
    with pytest.raises(ValueError, match="VIEWNEXT_ATTENTION"):
        install()
