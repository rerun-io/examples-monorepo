"""Every preset's tracker can be created: the model, its memory layout and the graph capture fit together."""

from pathlib import Path
from typing import Literal

import pytest

pytestmark = pytest.mark.integration

_DATA: Path = Path(__file__).resolve().parents[1] / "data"
_WEIGHTS: tuple[str, ...] = ("efficienttam/efficienttam_ti.pt", "sam2/sam2.1_hiera_small.pt", "yolo/yolo12x.pt")


@pytest.mark.skipif(
    not (_DATA / "inputs/indoors/crossing_arms/meta/global.npz").exists() or not all((_DATA / "weights" / name).exists() for name in _WEIGHTS),
    reason="mamma inputs or tracker weights (packages/mamma/data) are not downloaded",
)
@pytest.mark.parametrize("name", ["fast", "quality"])
def test_the_tracker_of_a_preset_starts(name: Literal["fast", "quality"], monkeypatch: pytest.MonkeyPatch) -> None:
    from mamma.datasets.mamma_npz import load_mamma_sequence
    from mamma.engine.presets import PipelinePreset, get_preset
    from mamma.tracking.tracker import MultiViewTracker

    monkeypatch.chdir(_DATA.parent)  # the presets name their weights from packages/mamma
    preset: PipelinePreset = get_preset(name, expected_subjects=1)
    cameras = load_mamma_sequence(_DATA / "inputs/indoors/crossing_arms").scaled_cameras(preset.resize_hw)
    tracker = MultiViewTracker(cameras, preset.tracker)
    assert not tracker.bootstrapped
