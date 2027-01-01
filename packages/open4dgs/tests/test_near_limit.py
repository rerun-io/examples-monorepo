"""``TrainedClip.render``'s ``near_m``: a camera does not see its own housing."""

import numpy as np
import pytest
import torch

pytest.importorskip("trigs", reason="TRiGS comes from recipes/open4dgs-trigs-src (open4dgs envs)")


@pytest.mark.integration
def test_a_black_splat_inside_the_limit_is_not_drawn_and_the_wall_behind_it_is() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU (gsplat rasterization)")
    from wall_helpers import static_cloud, wall_clip, wall_plane

    from open4dgs.trigs_adapter import TrainConfig, untrained_clip

    clip = wall_clip([torch.zeros(2, 64, 64, 3, dtype=torch.uint8)])
    wall = wall_plane(1.6, 80, scale=0.04, color=0.8)
    positions, scales = np.concatenate([wall.positions, [[0.0, 0.0, 0.05]]]), np.concatenate([wall.scales, [[0.03]]])
    housing = static_cloud(positions, scales=scales)
    housing.colors[:-1], housing.colors[-1] = 0.8, 0.0
    alone, behind = (untrained_clip(clip, cloud, TrainConfig(sh_degree=0), ()) for cloud in (wall, housing))
    clear = alone.render(alone.cameras, 0, 0)[0]
    assert behind.render(behind.cameras, 0, 0)[0].mean() < 0.95 * clear.mean()  # an untrained splat is nearly transparent
    torch.testing.assert_close(behind.render(behind.cameras, 0, 0, near_m=0.3)[0], clear, atol=1e-3, rtol=0.0)
