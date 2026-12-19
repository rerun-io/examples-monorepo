"""Attention backend selection for H3 DiT (`sdpa` or `cudnn`; lossy DiT `sage` removed)."""

from collections.abc import Iterator

import pytest
from diffsynth.models import minimax_h3_dit

from viewnext_rerun.kernels.attention import ATTENTIONS, UPSTREAM_ATTENTION, cudnn, install, sdpa


@pytest.fixture(autouse=True)
def upstream_kernel_restored(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("VIEWNEXT_ATTENTION", raising=False)
    monkeypatch.setattr(minimax_h3_dit, "_SINGLE_SEQUENCE_ATTENTION", minimax_h3_dit._SINGLE_SEQUENCE_ATTENTION)
    monkeypatch.setattr(minimax_h3_dit, "_SINGLE_SEQUENCE_ATTEND", minimax_h3_dit._SINGLE_SEQUENCE_ATTEND)
    yield


def installed() -> tuple[str, object]:
    return minimax_h3_dit._SINGLE_SEQUENCE_ATTENTION, minimax_h3_dit._SINGLE_SEQUENCE_ATTEND


def test_supported_dit_attentions_exclude_lossy_sage(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ATTENTIONS == ("sdpa", "cudnn")
    monkeypatch.setenv("VIEWNEXT_ATTENTION", "sage")
    with pytest.raises(ValueError, match="VIEWNEXT_ATTENTION"):
        install()


def test_without_a_choice_the_upstream_kernel_stays_and_the_report_says_so() -> None:
    before: tuple[str, object] = installed()
    assert install() == UPSTREAM_ATTENTION
    assert installed() == before


def test_the_route_default_is_installed_and_reported() -> None:
    assert install("sdpa") == "sdpa"
    assert installed() == ("sdpa", sdpa)


def test_the_environment_choice_wins_over_the_route_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VIEWNEXT_ATTENTION", "cudnn")
    assert install("sdpa") == "cudnn"
    assert installed() == ("sdpa", cudnn)
