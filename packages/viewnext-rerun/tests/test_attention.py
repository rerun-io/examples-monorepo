"""The fast route's DiT attention: SDPA through the upstream single-sequence hook."""

from collections.abc import Iterator

import pytest
from diffsynth.models import minimax_h3_dit

from viewnext_rerun.kernels.attention import install_sdpa, sdpa


@pytest.fixture(autouse=True)
def upstream_kernel_restored(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(minimax_h3_dit, "_SINGLE_SEQUENCE_ATTENTION", minimax_h3_dit._SINGLE_SEQUENCE_ATTENTION)
    monkeypatch.setattr(minimax_h3_dit, "_SINGLE_SEQUENCE_ATTEND", minimax_h3_dit._SINGLE_SEQUENCE_ATTEND)
    yield


def test_install_sdpa_routes_the_dit_attention_through_sdpa() -> None:
    assert install_sdpa() == "sdpa"
    assert minimax_h3_dit._SINGLE_SEQUENCE_ATTENTION == "sdpa"
    assert minimax_h3_dit._SINGLE_SEQUENCE_ATTEND is sdpa
