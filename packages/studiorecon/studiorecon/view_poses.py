"""The cameras that generated views were really made with: matched points of the views and the real pictures, one bundle adjustment.

The generator is asked for cameras but drifts from them, by a turn and a move together that differ from view to view. The
views show one room, so SIFT points matched among them and with the real pictures place every view in it. The real cameras are
held at their calibration, which fixes the world and its scale; the lenses are held at what was asked for. Runs on the CPU.
"""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from jaxtyping import Bool, Float32, Float64, Int64, UInt8
from numpy import ndarray
from open4dgs.catalog_clip import MultiViewClip
from posekit.ops.people_masks import dilate_mask
from scipy.sparse import coo_array, csc_array, diags_array
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from torch import Tensor

GROW_PX: int = 10
"""Growth of the ignored pixels: a point beside a person belongs to its outline."""
MAX_TURN_DEG: float = 40.0
"""Pictures that look further apart are not compared: SIFT finds only false matches there."""
MATCH_RATIO: float = 0.75
"""Largest distance of a match's descriptors, as a share of the distance to the next best."""
NEAREST_M: float = 1.0
"""Nearest point of the room to a camera. It ends the line on which another picture may show a pixel."""
MAX_DRIFT_PX: float = 12.0
"""How far from that line, drawn with the asked cameras, a match may lie."""
MIN_PARALLAX: float = 0.01
"""Spread of the rays to a point, radians: from one direction a point has no depth."""
FARTHEST_M: float = 50.0
"""Points beyond it are false matches, or have no parallax either."""
REAL_WEIGHT: float = 10.0
"""Say of a point in a real picture against one in a view: the real pictures are the room, the views only agree on one."""
LOSS_PX: tuple[float, float] = (4.0, 1.0)
"""Widths of the Cauchy loss in the first solve and in the second: inventions of the generator lose their say."""


@dataclass(frozen=True, slots=True)
class FittedCameras:
    """The cameras with which the views were made."""

    world_T_cam: Float64[ndarray, "n 4 4"]
    """OpenCV axes, metres. The asked camera where no point of a view was matched."""
    error_px: Float64[ndarray, " n"]
    """Median distance from a view's matched points to where the fit puts them; infinite without points."""
    points: Int64[ndarray, " n"]
    """Matched points in a view."""


@dataclass(frozen=True, slots=True)
class _Sightings:
    """Points of the room in the pictures."""

    camera: Int64[ndarray, " s"]
    """The picture."""
    uv: Float64[ndarray, "s 2"]
    """Where the picture shows the point."""
    point: Int64[ndarray, " s"]
    """The point, 0 to their number."""


def fit_cameras(
    rgb: UInt8[ndarray, "n h w 3"],
    ignored: Bool[ndarray, "n h w"],
    asked: Float64[ndarray, "n 4 4"],
    K: Float64[ndarray, "n 3 3"],
    clip: MultiViewClip,
    people: Bool[ndarray, "c clip_h clip_w"],
) -> FittedCameras:
    """Find the camera of every generated view.

    Args:
        rgb: The views.
        ignored: Their pixels that take no part: people and the generator's mark, not grown.
        asked: world_T_cam that the generator was told.
        K: The lenses it was told, pixel centres at integers.
        clip: The real pictures (the first frame of every camera) with their calibrated cameras.
        people: The people in the real pictures, not grown.
    """
    pictures: list[UInt8[ndarray, "_ _ 3"]] = [*rgb, *(frames[0].numpy() for frames in clip.frames)]
    poses: Float64[ndarray, "p 4 4"] = np.concatenate([asked, clip.world_T_cam.double().numpy()])
    lenses: Float64[ndarray, "p 3 3"] = np.concatenate([K, clip.K.double().numpy()])
    seen: _Sightings = _match_pictures(pictures, [*ignored, *people], poses, lenses)
    xyz, parallax = _meet(seen, poses, lenses)
    solid: Bool[ndarray, " s"] = ((parallax > MIN_PARALLAX) & (np.linalg.norm(xyz - poses[:, :3, 3].mean(axis=0), axis=1) < FARTHEST_M))[seen.point]
    kept, point = np.unique(seen.point[solid], return_inverse=True)
    seen, xyz = _Sightings(seen.camera[solid], seen.uv[solid], point), xyz[kept]
    for loss_px in LOSS_PX:
        poses, xyz = _adjust(seen, poses, lenses, xyz, np.arange(len(poses)) < len(rgb), loss_px)
    error: Float64[ndarray, " s"] = np.linalg.norm(_project(seen, poses, lenses, xyz)[1] - seen.uv, axis=1)
    points: Int64[ndarray, " n"] = np.bincount(seen.camera, minlength=len(poses))[: len(rgb)]
    return FittedCameras(
        world_T_cam=poses[: len(rgb)],
        error_px=np.array([np.median(error[seen.camera == view]) if points[view] else np.inf for view in range(len(rgb))]),
        points=points,
    )


def _match_pictures(
    pictures: list[UInt8[ndarray, "_ _ 3"]], ignored: list[Bool[ndarray, "_ _"]], poses: Float64[ndarray, "p 4 4"], K: Float64[ndarray, "p 3 3"]
) -> _Sightings:
    """SIFT points that three or more pictures share."""
    sift = cv2.SIFT.create(contrastThreshold=0.02)
    places: list[Float64[ndarray, "_ 2"]] = []
    looks: list[Float32[Tensor, "_ 128"]] = []
    for picture, mask in zip(pictures, ignored, strict=True):
        points, descriptors = sift.detectAndCompute(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), (~dilate_mask(mask, GROW_PX)).astype(np.uint8))
        places.append(np.array([point.pt for point in points], dtype=np.float64).reshape(-1, 2))
        looks.append(torch.nn.functional.normalize(torch.from_numpy(np.zeros((0, 128), np.float32) if descriptors is None else descriptors)))
    sizes: list[int] = [len(uv) for uv in places]
    first: Int64[ndarray, " p"] = np.cumsum([0, *sizes[:-1]])

    links: list[Int64[ndarray, "_ 2"]] = [np.zeros((0, 2), dtype=np.int64)]
    ahead: Float64[ndarray, "p 3"] = poses[:, :3, 2]
    for a, b in np.argwhere(np.triu(ahead @ ahead.T > np.cos(np.radians(MAX_TURN_DEG)), 1)):
        if min(sizes[a], sizes[b]) < 2:
            continue
        alike: Float32[Tensor, "a b"] = looks[a] @ looks[b].T
        best, other = alike.topk(2, dim=1)
        distance: Float32[Tensor, "a 2"] = (2.0 - 2.0 * best).clamp(min=0.0).sqrt()
        found: Bool[Tensor, " a"] = (distance[:, 0] < MATCH_RATIO * distance[:, 1]) & (alike.argmax(dim=0)[other[:, 0]] == torch.arange(sizes[a]))
        i: Int64[ndarray, " m"] = found.nonzero()[:, 0].numpy()
        j: Int64[ndarray, " m"] = other[found, 0].numpy()
        # Picture b shows a pixel of a between its places for a point at NEAREST_M and one at infinity.
        b_T_a: Float64[ndarray, "4 4"] = np.linalg.inv(poses[b]) @ poses[a]
        rays: Float64[ndarray, "m 3"] = np.c_[places[a][i], np.ones(len(i))] @ np.linalg.inv(K[a]).T @ b_T_a[:3, :3].T
        far, near = rays @ K[b].T, (rays * NEAREST_M + b_T_a[:3, 3]) @ K[b].T
        front: Bool[ndarray, " m"] = (far[:, 2] > 0.05) & (near[:, 2] > 0.05)
        i, j = i[front], j[front]
        end: Float64[ndarray, "m 2"] = far[front, :2] / far[front, 2:]
        line: Float64[ndarray, "m 2"] = near[front, :2] / near[front, 2:] - end
        offset: Float64[ndarray, "m 2"] = places[b][j] - end
        along: Float64[ndarray, " m"] = np.clip((offset * line).sum(axis=1) / np.maximum((line**2).sum(axis=1), 1e-9), 0.0, 1.0)
        good: Bool[ndarray, " m"] = np.linalg.norm(offset - along[:, None] * line, axis=1) < MAX_DRIFT_PX
        links.append(np.stack([i[good] + first[a], j[good] + first[b]], axis=1))

    # A point is what the matches connect. One that lies twice in a picture holds a false match and is left out.
    joined: Int64[ndarray, "m 2"] = np.concatenate(links)
    total: int = sum(sizes)
    label = connected_components(coo_array((np.ones(len(joined)), joined.T), shape=(total, total)), directed=False)[1]
    camera: Int64[ndarray, " f"] = np.repeat(np.arange(len(sizes)), sizes)
    pairs, times = np.unique(np.stack([label, camera], axis=1), axis=0, return_counts=True)
    views: Int64[ndarray, " t"] = np.bincount(label, minlength=1)
    views[pairs[times > 1, 0]] = 0
    use: Int64[ndarray, " s"] = np.flatnonzero(views[label] >= 3)
    return _Sightings(camera[use], np.concatenate(places)[use], np.unique(label[use], return_inverse=True)[1])


def _meet(seen: _Sightings, poses: Float64[ndarray, "p 4 4"], K: Float64[ndarray, "p 3 3"]) -> tuple[Float64[ndarray, "t 3"], Float64[ndarray, " t"]]:
    """The place nearest to all rays of every point, and how far apart the rays' directions are, radians."""
    count: int = int(seen.point.max(initial=-1)) + 1
    rays: Float64[ndarray, "s 3"] = np.einsum("sij,sj->si", (poses[:, :3, :3] @ np.linalg.inv(K))[seen.camera], np.c_[seen.uv, np.ones(len(seen.uv))])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    across: Float64[ndarray, "s 3 3"] = np.eye(3) - rays[:, :, None] * rays[:, None]
    normal: Float64[ndarray, "t 3 3"] = np.zeros((count, 3, 3))
    target: Float64[ndarray, "t 3"] = np.zeros((count, 3))
    np.add.at(normal, seen.point, across)
    np.add.at(target, seen.point, np.einsum("sij,sj->si", across, poses[seen.camera, :3, 3]))
    spread: Float64[ndarray, " t"] = np.sqrt(np.maximum(np.linalg.eigvalsh(normal)[:, 0], 0.0) / np.bincount(seen.point, minlength=count))
    return np.linalg.solve(normal + 1e-9 * np.eye(3), target[..., None])[..., 0], spread


def _project(
    seen: _Sightings, poses: Float64[ndarray, "p 4 4"], K: Float64[ndarray, "p 3 3"], xyz: Float64[ndarray, "t 3"]
) -> tuple[Float64[ndarray, "s 3"], Float64[ndarray, "s 2"]]:
    """Every sighting's point in its camera's axes, and its pixel."""
    pose: Float64[ndarray, "s 4 4"] = poses[seen.camera]
    local: Float64[ndarray, "s 3"] = np.einsum("sji,sj->si", pose[:, :3, :3], xyz[seen.point] - pose[:, :3, 3])
    image: Float64[ndarray, "s 3"] = np.einsum("sij,sj->si", K[seen.camera], local)
    return local, image[:, :2] / image[:, 2:]


def _adjust(
    seen: _Sightings, poses: Float64[ndarray, "p 4 4"], K: Float64[ndarray, "p 3 3"], xyz: Float64[ndarray, "t 3"], free: Bool[ndarray, " p"], loss_px: float
) -> tuple[Float64[ndarray, "p 4 4"], Float64[ndarray, "t 3"]]:
    """Bundle adjustment of the free poses and all points: Levenberg-Marquardt with a Cauchy loss, the lenses held."""
    say: Float64[ndarray, " s"] = np.where(free[seen.camera], 1.0, REAL_WEIGHT)

    def score(local: Float64[ndarray, "s 3"], uv: Float64[ndarray, "s 2"]) -> tuple[float, Float64[ndarray, " s"]]:
        """The cost, and every sighting's weight in the next step; a point behind its camera costs like one 100 widths off."""
        off: Float64[ndarray, " s"] = np.where(local[:, 2] > 0.05, ((uv - seen.uv) ** 2).sum(axis=1) / loss_px**2, 1e4)
        return float((say * np.log1p(off)).sum()), np.where(local[:, 2] > 0.05, say / (1.0 + off), 0.0)

    count: int = len(seen.uv)
    cameras: int = 6 * len(poses)
    columns: Int64[ndarray, "s 9"] = np.concatenate([6 * seen.camera[:, None] + np.arange(6), cameras + 3 * seen.point[:, None] + np.arange(3)], axis=1)
    damping: float = 1e-4
    local, uv = _project(seen, poses, K, xyz)
    cost, weight = score(local, uv)
    for _ in range(50):
        lens: Float64[ndarray, "s 3 3"] = K[seen.camera]
        image: Float64[ndarray, "s 2 3"] = (lens[:, :2] - uv[:, :, None] * lens[:, 2:]) / local[:, 2, None, None]
        to_point: Float64[ndarray, "s 2 3"] = image @ poses[seen.camera, :3, :3].swapaxes(1, 2)
        to_turn: Float64[ndarray, "s 2 3"] = np.cross(image, local[:, None])
        blocks: Float64[ndarray, "s 2 9"] = np.concatenate([to_turn, -to_point, to_point], axis=2) * np.sqrt(weight)[:, None, None]
        blocks[~free[seen.camera], :, :6] = 0.0
        jacobian = csc_array((blocks.ravel(), columns.repeat(2, axis=0).ravel(), np.arange(0, 18 * count + 1, 9)), shape=(cameras + 3 * len(xyz), 2 * count))
        normal = csc_array(jacobian @ jacobian.T)
        slope: Float64[ndarray, " x"] = jacobian @ ((uv - seen.uv) * np.sqrt(weight)[:, None]).ravel()
        while True:
            damped = csc_array(normal + diags_array(damping * normal.diagonal() + 1e-9))
            step: Float64[ndarray, " x"] = -splu(damped, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}).solve(slope)
            moves: Float64[ndarray, "p 6"] = step[:cameras].reshape(-1, 6)
            new_poses: Float64[ndarray, "p 4 4"] = poses.copy()
            new_poses[:, :3, :3] = poses[:, :3, :3] @ Rotation.from_rotvec(moves[:, :3]).as_matrix()
            new_poses[:, :3, 3] += moves[:, 3:]
            new_xyz: Float64[ndarray, "t 3"] = xyz + step[cameras:].reshape(-1, 3)
            local, uv = _project(seen, new_poses, K, new_xyz)
            new_cost, weight = score(local, uv)
            if new_cost < cost:
                break
            damping *= 5.0
            if damping > 1e6:
                return poses, xyz
        poses, xyz, gain, cost = new_poses, new_xyz, cost - new_cost, new_cost
        damping /= 5.0
        if gain < 1e-4 * cost:
            break
    return poses, xyz
