import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from viewnext_rerun.runtime import fast_postprocess as fast
from viewnext_rerun.studio import CANVASES, watermark_box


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


@pytest.mark.parametrize("aspect", CANVASES)
def test_the_watermark_stays_in_the_box_that_users_of_a_view_leave_out(aspect: str) -> None:
    from viewnext.cameras import canvas_for  # pyrefly: ignore[missing-import]

    assert canvas_for(1, 1, "768p", aspect) == CANVASES[aspect]
    marked: np.ndarray = np.asarray(fast.watermark(Image.new("RGB", CANVASES[aspect]))).max(axis=2) > 0
    x0, y0, x1, y1 = watermark_box(CANVASES[aspect])
    assert marked[y0:y1, x0:x1].any(axis=0).mean() > 0.9
    marked[y0:y1, x0:x1] = False
    assert not marked.any()


def test_install_replaces_only_the_watermark_the_space_calls() -> None:
    from types import SimpleNamespace

    app: SimpleNamespace = SimpleNamespace()
    fast.install_fast_postprocess(app)
    assert vars(app) == {"watermark": fast.watermark}
