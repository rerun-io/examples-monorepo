"""GSI RoboCap-10k on a downloaded episode (golden: compares with GSI's own joints): it converts, and the MANO parameters the
reader hands somafit, posed by simplecv here, land on those joints."""

import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from simplecv.ops.mano.mano_np import MANOLayerNP

from dataforge.datasets.gsi_robocap import GsiRobocapConfig
from dataforge.datasets.gsi_robocap_hands import GSI_TIPS, read_hands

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
        poses = Rotation.from_matrix(hand.rotations.reshape(-1, 3, 3).astype(np.float64)).as_rotvec().reshape(-1, 48).astype(np.float32)
        layer = MANOLayerNP(side=hand.side, betas=hand.betas, use_pca=False, fix_left_shapedirs=hand.fix_left_shapedirs)  # type: ignore[arg-type]
        vertices, joints = layer(poses, np.zeros((len(poses), 3), dtype=np.float32))
        joints[:, [4, 8, 12, 16, 20]] = vertices[:, list(GSI_TIPS)]  # GSI's tips, not simplecv's
        joints += (hand.wrist - joints[:, 0])[:, None]
        error_mm: np.ndarray = np.linalg.norm(joints - hand.keypoints, axis=-1) * 1000.0
        assert error_mm.max() < 0.01, f"{hand.side}: MANO from GSI's parameters is {error_mm.max():.4f} mm off GSI's joints"
