"""GSI RoboCap-10k on a downloaded episode (golden: compares with GSI's own joints): it converts, and GSI's MANO, posed from the pose layer, lands on those joints."""

import os
from pathlib import Path

import numpy as np
import pytest

from dataforge.datasets.gsi_robocap import GsiRobocapConfig
from dataforge.datasets.gsi_robocap_hands import read_hands

SMALLEST: str = "ep_733a70f77294db6733d79ae3"
"""The smallest of the ten picked episodes (34.7 MB, 368 frames)."""


@pytest.mark.golden
def test_a_downloaded_episode_converts_and_its_mano_lands_on_gsis_keypoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw: Path = Path(os.environ.get("GSI_ROBOCAP_RAW_ROOT", "/nonexistent"))
    if not (raw / "manifest.parquet").is_file() or not (raw / f"episodes/{SMALLEST}.rrd").is_file():
        pytest.skip(f"needs a RoboCap-10k raw root with the manifest and {SMALLEST}.rrd in GSI_ROBOCAP_RAW_ROOT (dataforge-download gsi-robocap)")
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "out"))
    dataset = GsiRobocapConfig(root=raw, sequences=(SMALLEST,)).setup()
    [(identity, source)] = dataset.discover()
    dataset.convert(identity, source, force=False)

    targets: dict[str, Path] = dataset.targets(identity)
    assert all(targets[layer].is_file() for layer in ("base", "pose", "projections", "actions"))
    for hand in read_hands(targets["pose"]):
        assert hand.present.all(), f"every {hand.side} row of this episode is usable"
        error_mm: np.ndarray = np.linalg.norm(hand.joints - hand.keypoints, axis=-1) * 1000.0
        assert error_mm.max() < 0.01, f"{hand.side}: MANO from GSI's parameters is {error_mm.max():.4f} mm off GSI's joints"
