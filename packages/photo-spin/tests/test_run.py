"""A whole run with the real models: one photo in; cut-out, video, masks and 3D out."""

import zipfile
from pathlib import Path

import av
import numpy as np
import pytest
import rerun as rr
import torch
from minimax_h3.download import h3_files, models_dir
from simplecv.gpu_memory import free_gpu_gb

from photo_spin.apis.download import BIREFNET, CONTROL, EXAMPLES_DIR, REF2V_TURBO, SOUND_VAE
from photo_spin.apis.run import RunResult, SpinConfig, run
from photo_spin.results import Results
from photo_spin.spin import FOLLOW_NEED_GB, Models
from photo_spin.steps import Steps

pytestmark = pytest.mark.integration


def test_a_photo_becomes_a_person_who_turns_once(tmp_path: Path) -> None:
    photo: Path = EXAMPLES_DIR / "yoga.jpg"
    files = h3_files("ref2va")
    weights: list[Path] = [models_dir() / part.folder / part.patterns[0].removesuffix("/*") for part in (REF2V_TURBO, SOUND_VAE, BIREFNET, CONTROL)]
    missing: list[Path] = [path for path in (photo, files.prompt_encoder, *weights) if not path.exists()]
    if missing:
        pytest.skip(f"needs {missing[0]} (run: pixi run -e photo-spin _photo-spin-download)")
    need: float = FOLLOW_NEED_GB
    if not torch.cuda.is_available() or free_gpu_gb() < need:
        pytest.skip(f"needs a GPU with {need:.0f} GB free")
    results: Results = Results()
    with rr.RecordingStream("photo-spin-test"):
        result: RunResult = run(SpinConfig(photo, tmp_path, seed=42, steps=Steps()), Models(), results, print)

    if "request access" in result.body_note:
        pytest.skip(result.body_note)
    assert result.body_note == ""
    assert result.ran == ["cut_out", "video", "masks", "scene"]
    _, video_file, _, rgba, _ = result.files
    with av.open(str(video_file)) as video:
        shapes: list[tuple[int, int]] = [(frame.width, frame.height) for frame in video.decode(video=0)]
    assert shapes == [(1344, 768)] * 124
    with zipfile.ZipFile(rgba) as archive:
        assert len(archive.namelist()) == 124
    # A still person who really turns gives cameras all around at one distance; noise or a frozen picture does not.
    (made,) = results.videos.values()
    assert made.scene is not None
    centres = made.scene.scene.world_T_cam[:, :3, 3]
    distance = np.linalg.norm(centres, axis=1)
    assert distance.std() / distance.mean() < 0.1
    angles = np.unwrap(np.arctan2(centres[:, 0], centres[:, 2]))
    steps = np.diff(angles)
    assert 340 < abs(np.degrees(steps.sum())) < 380
    assert (np.sign(steps) == np.sign(steps.sum())).all()  # never back
