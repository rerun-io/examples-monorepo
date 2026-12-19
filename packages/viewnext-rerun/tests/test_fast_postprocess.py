import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from viewnext_rerun.runtime import fast_postprocess as fast


@pytest.fixture(autouse=True)
def space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(sys.prefix) / "share" / "viewnext-space"))


@pytest.mark.parametrize("size", [(640, 480), (320, 640), (64, 64)])
def test_watermark_matches_space(size: tuple[int, int]) -> None:
    from viewnext.watermark import watermark  # pyrefly: ignore[missing-import]

    pixels: np.ndarray = np.random.default_rng(42).integers(256, size=(*size, 3), dtype=np.uint8)
    image: Image.Image = Image.fromarray(pixels)
    expected: np.ndarray = np.asarray(watermark(image), dtype=np.int16)
    assert np.abs(expected - np.asarray(fast.watermark(image))).max() <= 1
    np.testing.assert_array_equal(image, pixels)


def test_install_replaces_only_the_watermark_the_space_calls() -> None:
    from types import SimpleNamespace

    app: SimpleNamespace = SimpleNamespace()
    fast.install_fast_postprocess(app)
    assert vars(app) == {"watermark": fast.watermark}
