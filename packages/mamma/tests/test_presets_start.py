"""Every preset's tracker can be created: the model, its memory layout and the graph capture fit together."""

from pathlib import Path

import pytest

from mamma.engine.presets import PipelinePreset, PresetName, get_preset

_PACKAGE: Path = Path(__file__).resolve().parents[1]
_CLIP: Path = _PACKAGE / "data/inputs/indoors/crossing_arms"


def test_the_quality_preset_captures_no_graphs() -> None:
    """SAM 2.1 copies frame indices to the device on every tick, which a CUDA graph cannot replay."""
    assert not get_preset("quality").tracker.cuda_graph


@pytest.mark.integration
@pytest.mark.parametrize("name", ["fast", "quality"])
def test_the_tracker_of_a_preset_starts(name: PresetName, monkeypatch: pytest.MonkeyPatch) -> None:
    from posekit.models import YoloDetectorConfig
    from posekit.multiview_people.reference_tracker import MultiViewTracker

    from mamma.datasets.mamma_npz import load_mamma_sequence

    monkeypatch.chdir(_PACKAGE)  # the presets name their weights from here
    preset: PipelinePreset = get_preset(name, expected_subjects=1)
    assert preset.tracker.sam2_checkpoint is not None and isinstance(preset.tracker.detector, YoloDetectorConfig)
    for asset in (_CLIP / "meta/global.npz", preset.tracker.sam2_checkpoint, Path(preset.tracker.detector.weights)):
        if not asset.exists():
            pytest.skip(f"{asset} is not downloaded")
    cameras = [camera.to_pinhole_parameters() for camera in load_mamma_sequence(_CLIP).scaled_cameras(preset.resize_hw)]
    assert not MultiViewTracker(cameras, preset.tracker).bootstrapped
