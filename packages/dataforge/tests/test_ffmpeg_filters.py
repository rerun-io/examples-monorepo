"""ffmpeg CUDA capability detection."""

import pytest

from dataforge import video_encoding as video

HWACCELS: str = "Hardware acceleration methods:\ncuda\n"


@pytest.mark.parametrize(("filters", "expected"), [
    (" ... scale_cuda V->V Scale CUDA frames\n", True),
    (" ... scale V->V Scale frames\n", False),
    (" ... scale_cuda_extra V->V Other filter\n", False),
])
def test_filter_probe_answer(filters: str, expected: bool) -> None:
    assert ("scale_cuda" in (video.parse_cuda_filters(HWACCELS, filters) or ())) is expected
