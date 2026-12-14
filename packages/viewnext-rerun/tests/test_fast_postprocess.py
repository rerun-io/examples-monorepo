import sys
from pathlib import Path
from typing import Any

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


def test_archive_matches_ordered_jpegs(tmp_path: Path) -> None:
    import zipfile

    images: list[Image.Image] = [Image.new("RGB", (320, 240), color) for color in ("red", "blue")]
    names: list[str] = fast.encode_stills(images, tmp_path, "job")
    assert names == ["job-00.jpg", "job-01.jpg"]
    with zipfile.ZipFile(tmp_path / "job.zip") as archive:
        assert archive.namelist() == ["viewnext-view-01.jpg", "viewnext-view-02.jpg"]
        for i, name in enumerate(names):
            assert archive.read(archive.namelist()[i]) == (tmp_path / name).read_bytes()
            with Image.open(tmp_path / name) as jpeg:
                px: Any = jpeg.getpixel((0, 0))
                assert px[2 * i] >= 250


def test_mp4_round_trip(tmp_path: Path) -> None:
    import imageio.v3 as iio

    path: Path = tmp_path / "video.mp4"
    frames: list[Image.Image] = [Image.new("RGB", (320, 240), color) for color in ("black", "white")]
    fast.encode_mp4(frames, path, fps=12)
    decoded: np.ndarray = iio.imread(path)
    assert decoded.shape == (2, 240, 320, 3)
    assert iio.immeta(path)["fps"] == 12
    for frame, original in zip(decoded, frames, strict=True):
        assert np.abs(frame.astype(np.int16) - np.asarray(fast.watermark(original))).mean() < 1
