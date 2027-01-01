"""``InitCloud.scales``: rows that know their size start with it, also after a trip through the cloud's recording."""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import torch


def test_rows_start_at_their_own_size(tmp_path: Path) -> None:
    pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")
    from wall_helpers import static_cloud

    from open4dgs.init_cloud import log_init_cloud, read_init_cloud
    from open4dgs.trigs_adapter import init_params

    n: int = 12
    sizes = np.linspace(0.02, 0.3, n, dtype=np.float32)
    cloud = static_cloud(np.random.default_rng(0).normal(size=(n, 3)), scales=sizes)
    recording = rr.RecordingStream("open4dgs-test", recording_id="s")
    recording.save(tmp_path / "cloud.rrd")
    log_init_cloud(cloud, recording)
    recording.disconnect()
    params, _, _ = init_params(read_init_cloud(tmp_path / "cloud.rrd"), 0, torch.device("cpu"))
    np.testing.assert_allclose(params["scales"].detach().exp().numpy(), np.repeat(sizes[:, None], 3, axis=1), rtol=1e-5)
