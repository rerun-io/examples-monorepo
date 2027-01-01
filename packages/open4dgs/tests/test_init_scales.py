"""``InitCloud.scales``: rows that know their size start with it, also after a trip through the cloud's recording."""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch


def test_rows_start_at_their_own_size(tmp_path: Path) -> None:
    pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")
    from open4dgs.init_cloud import InitCloud, log_init_cloud, read_init_cloud
    from open4dgs.trigs_adapter import init_params

    n: int = 12
    sizes = np.linspace(0.02, 0.3, n, dtype=np.float32)
    cloud = InitCloud(
        positions=np.random.default_rng(0).normal(size=(n, 3)).astype(np.float32),
        velocities=np.zeros((n, 3), np.float32),
        colors=np.full((n, 3), 0.5, np.float32),
        times=np.zeros((n, 1), np.float32),
        frames=np.zeros(n, np.int32),
        frame_start=0,
        frame_end=1,
        keyframe_step=1,
        fps=30.0,
        source_frame_start=0,
        dataset="d",
        segment_id="s",
        method="test",
        scales=sizes[:, None],
        is_static=np.ones(n, bool),
        dynamic_allowed=np.zeros(n, bool),
    )
    recording = rr.RecordingStream("open4dgs-test", recording_id="s")
    recording.save(tmp_path / "cloud.rrd")
    log_init_cloud(cloud, recording)
    recording.disconnect()
    params, _, _ = init_params(read_init_cloud(tmp_path / "cloud.rrd"), 0, torch.device("cpu"))
    np.testing.assert_allclose(params["scales"].detach().exp().numpy(), np.repeat(sizes[:, None], 3, axis=1), rtol=1e-5)
