"""Goal clause 4: the streaming loop performs no intermediate disk writes.

Two layers:
1. Static audit — no file-write calls in the hot-loop modules.
2. Runtime check — a short end-to-end run (when local data exists) creates no
   files anywhere under the package tree.
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

_PKG: Path = Path(__file__).parent.parent
_SRC: Path = _PKG / "src" / "mamma"
_HOT_LOOP_MODULES: tuple[str, ...] = ("engine", "landmarks", "fitting", "viz", "eval")
_WRITE_PATTERNS: re.Pattern = re.compile(
    r"""open\([^)]*['"][wax]b?['"]|\.write_text\(|\.write_bytes\(|np\.save|np\.savez|torch\.save|\.to_csv\(|cv2\.imwrite|imageio\.|mkdir\(""",
)

_DATA: Path = _PKG / "data"
needs_data = pytest.mark.skipif(
    not (_DATA / "inputs/indoors/crossing_arms/meta/global.npz").exists()
    or not (_DATA / "weights/ma_2d/mamma_mask_full_cvpr.safetensors").exists(),
    reason="local data/weights not downloaded",
)


def test_hot_loop_modules_have_no_write_calls() -> None:
    import posekit.multiview_people.reference_tracker as tracker

    offenders: list[str] = []
    # The tracker lives in posekit: its files are part of the hot loop.
    tracking: Path = Path(tracker.__file__).parent
    shared: list[Path] = [tracking / f"{name}.py" for name in ("reference_tracker", "reference_identity", "mask_engine", "detection", "tracks")]
    for folder, files in [*((_SRC / m, sorted((_SRC / m).rglob("*.py"))) for m in _HOT_LOOP_MODULES), (tracking, shared)]:
        for py in files:
            if py.name == "tensorrt_backend.py":
                # export/build are offline engine-prep (write the .plan cache);
                # the runtime MammaNetTrtRunner only reads. Covered instead by
                # the runtime file-tree diff below.
                continue
            for lineno, line in enumerate(py.read_text().splitlines(), start=1):
                if _WRITE_PATTERNS.search(line) and "rb" not in line:
                    offenders.append(f"{py.relative_to(folder)}:{lineno}: {line.strip()}")
    assert not offenders, "file-write calls found in streaming modules:\n" + "\n".join(offenders)


@needs_data
@pytest.mark.integration
def test_streaming_run_creates_no_files() -> None:
    import rerun as rr
    from posekit.multiview_people.reference_tracker import MultiViewTracker
    from simplecv.video_io import TorchCodecMultiVideoReader

    from mamma.datasets.mamma_npz import load_mamma_sequence
    from mamma.engine.pipeline import StreamingPipeline
    from mamma.engine.presets import mamma_tracker
    from mamma.fitting.stage import FittingStage
    from mamma.fitting.window_fitter import FitterConfig
    from mamma.landmarks.estimator import LandmarkEstimator
    from mamma.viz.stream_logger import StreamLogger

    rr.init("no-disk-writes-test", strict=True)
    memory_sink = rr.memory_recording()  # noqa: F841 — keeps logs in RAM

    before: set[Path] = {p for p in _PKG.rglob("*") if p.is_file()}

    sequence = load_mamma_sequence(_DATA / "inputs/indoors/crossing_arms")
    resize_hw: tuple[int, int] = (720, 1280)
    scaled = [c.scaled_to(height=resize_hw[0], width=resize_hw[1]) for c in sequence.cameras]
    tracker_cfg = dataclasses.replace(mamma_tracker(expected_subjects=1), sam2_checkpoint=_DATA / "weights/efficienttam/efficienttam_ti.pt")
    fitter_cfg = FitterConfig(
        smplx_model_dir=_DATA / "body_models",
        downsampled_verts_pkl=_DATA / "body_models/downsampled_verts/verts_512.pkl",
        window_size=4,
        bootstrap_iters=10,
        tick_iters=2,
    )
    pipeline = StreamingPipeline(
        sequence,
        TorchCodecMultiVideoReader(list(sequence.video_paths), device="cuda", resize_hw=resize_hw),
        StreamLogger(sequence, resize_hw=resize_hw),
        tracker=MultiViewTracker([cam.to_pinhole_parameters() for cam in scaled], tracker_cfg),
        landmarks=LandmarkEstimator(_DATA / "weights/ma_2d/mamma_mask_full_cvpr.safetensors"),
        fitting=FittingStage(scaled, fitter_cfg),
    )
    pipeline.run(max_frames=8, start_frame=60)

    after: set[Path] = {p for p in _PKG.rglob("*") if p.is_file()}
    new_files: set[Path] = after - before
    assert not new_files, f"streaming run created files: {sorted(new_files)[:10]}"
