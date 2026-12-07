"""The FP8 calibration sampler: pairs first, then spreads its picks over the paired frames of each capture."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("dataforge", reason="the raw .mov decoders (dataforge) live in the prompt-da-stream envs")
pytest.importorskip("torchcodec", reason="raw video decode deps live in the prompt-da-stream envs")
pytest.importorskip("tsdf_rs", reason="the raw conversion's TSDF (packages/tsdf-rs) lives in the prompt-da-stream envs")

from rerun_prompt_da.apis.promptda_calibrate import spread_pairs  # noqa: E402


def _capture(depth_frames: range, frames: int = 1000) -> tuple[np.ndarray, list[Path], np.ndarray]:
    """Wide frames at 60 Hz; low-resolution depth only at ``depth_frames``, 0.5 ms after its wide frame."""
    wide_times: np.ndarray = 100.0 + np.arange(frames, dtype=np.float64) / 60.0
    depth_times: np.ndarray = wide_times[list(depth_frames)] + 0.0005
    return wide_times, [Path(f"{time:.6f}.png") for time in depth_times], depth_times


def test_picks_spread_over_the_paired_frames_not_over_the_capture() -> None:
    """Depth exists only for frames 600-899: four picks span that stretch, end to end, each with its own depth."""
    wide_times, depth_paths, depth_times = _capture(range(600, 900))
    pairs: list[tuple[int, Path]] = spread_pairs(wide_times, depth_paths, depth_times, 4)
    assert [frame for frame, _ in pairs] == [600, 700, 799, 899]
    assert len({path for _, path in pairs}) == 4


def test_too_few_pairs_is_a_named_error() -> None:
    wide_times, depth_paths, depth_times = _capture(range(500, 503))
    with pytest.raises(ValueError, match="only 3 wide frames pair"):
        spread_pairs(wide_times, depth_paths, depth_times, 4)
