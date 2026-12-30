"""``edge_free_mask`` against LoopMap's own NumPy rule, ``loopmap.utils.edges.non_edge_masks``."""

import numpy as np
import pytest
import torch
from conftest import integration, requires_cuda
from jaxtyping import Bool, Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation

from monopriors.depth_edges import edge_free_mask

HEIGHT: int = 120
WIDTH: int = 160
NUM_CAMS: int = 10
"""More than one batch of cameras."""


def _intrinsics(num_cams: int) -> Float32[ndarray, "num_cams 3 3"]:
    focals: Float32[ndarray, "num_cams"] = np.linspace(90.0, 220.0, num_cams, dtype=np.float32)
    K: Float32[ndarray, "num_cams 3 3"] = np.tile(np.eye(3, dtype=np.float32), (num_cams, 1, 1))
    K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = focals, 1.03 * focals, WIDTH / 2, HEIGHT / 2
    return K


def _room(num_cams: int) -> Float32[ndarray, "num_cams h w"]:
    """A wavy wall with boxes in front of it, sensor-like noise that grows with the camera index, and pixels without a depth."""
    rng: np.random.Generator = np.random.default_rng(3)
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH]
    depth: Float64[ndarray, "num_cams h w"] = np.stack(
        [3.0 + 0.3 * np.sin(columns / (9.0 + cam)) + 0.2 * np.cos(rows / (7.0 + cam)) + 0.004 * columns for cam in range(num_cams)]
    )
    for cam in range(num_cams):
        for top, left in rng.integers(5, 80, size=(4, 2)):
            depth[cam, top : top + 25, left : left + 30] -= rng.uniform(0.05, 1.5)
    depth += rng.normal(0.0, 0.002, depth.shape) * np.arange(num_cams)[:, None, None]
    depth[:, 40:50, 20:35] = 0.0
    depth[:, 60, 60] = np.nan
    depth[:, 61, 90] = np.inf
    depth[:, 0, :4] = -1.0
    return depth.astype(np.float32)


def _loopmap_mask(depth: Float32[ndarray, "num_cams h w"], K: Float32[ndarray, "num_cams 3 3"]) -> Bool[ndarray, "num_cams h w"]:
    """LoopMap's rule reads world points, so put the cameras at arbitrary poses."""
    edges = pytest.importorskip("loopmap.utils.edges", reason="LoopMap is installed only in the monoprior environments")
    num_cams: int = len(depth)
    world_T_cam: Float32[ndarray, "num_cams 4 4"] = np.tile(np.eye(4, dtype=np.float32), (num_cams, 1, 1))
    world_T_cam[:, :3, :3] = Rotation.random(num_cams, random_state=5).as_matrix()
    world_T_cam[:, :3, 3] = np.random.default_rng(5).normal(size=(num_cams, 3))
    rows, columns = np.mgrid[0:HEIGHT, 0:WIDTH] + 0.5
    pixels: Float64[ndarray, "h w 3"] = np.stack([columns, rows, np.ones_like(rows)], axis=-1)
    with np.errstate(invalid="ignore"):
        cam_points: Float64[ndarray, "num_cams h w 3"] = np.einsum("nij,hwj->nhwi", np.linalg.inv(K), pixels) * depth[..., None]
        points: Float64[ndarray, "num_cams h w 3"] = (
            np.einsum("nij,nhwj->nhwi", world_T_cam[:, :3, :3], cam_points) + world_T_cam[:, None, None, :3, 3]
        )
    return edges.non_edge_masks(points.astype(np.float32), world_T_cam)


def _assert_same_mask(device: str) -> None:
    depth: Float32[ndarray, "num_cams h w"] = _room(NUM_CAMS)
    K: Float32[ndarray, "num_cams 3 3"] = _intrinsics(NUM_CAMS)
    expected: Bool[ndarray, "num_cams h w"] = _loopmap_mask(depth, K)

    kept: Bool[ndarray, "num_cams h w"] = edge_free_mask(torch.from_numpy(depth).to(device), torch.from_numpy(K).to(device)).numpy(force=True)

    assert 0.02 < (~expected).mean() < 0.5
    # An angle within float32 rounding of the threshold may fall on either side: one of the 192,000 pixels at most.
    assert (kept != expected).sum() <= 1


def test_mask_equals_loopmaps_numpy_rule() -> None:
    _assert_same_mask("cpu")


@integration
@requires_cuda
def test_mask_equals_loopmaps_numpy_rule_on_cuda() -> None:
    _assert_same_mask("cuda")


def test_only_the_two_columns_at_a_step_are_edges() -> None:
    depth = torch.full((1, HEIGHT, WIDTH), 2.0)
    depth[..., 80:] = 4.0

    kept = edge_free_mask(depth, torch.from_numpy(_intrinsics(1)))

    assert torch.nonzero(~kept.all(dim=1)[0]).flatten().tolist() == [79, 80]
    assert not kept[..., 79:81].any()


def test_a_steep_plane_has_no_edge() -> None:
    """Neighbouring depths differ by more than 3 %, but the normal is the same everywhere."""
    K = torch.from_numpy(_intrinsics(1))
    columns = (torch.arange(WIDTH, dtype=torch.float32) + 0.5 - K[0, 0, 2]) / K[0, 0, 0]
    depth = (1.0 / (1.0 - 1.1 * columns)).expand(1, HEIGHT, WIDTH).clone()
    assert (depth[..., 1:] / depth[..., :-1] - 1.0).max() > 0.03

    assert edge_free_mask(depth, K).all()


def test_a_camera_without_any_depth_is_kept_whole() -> None:
    assert edge_free_mask(torch.zeros((2, HEIGHT, WIDTH)), torch.from_numpy(_intrinsics(2))).all()
