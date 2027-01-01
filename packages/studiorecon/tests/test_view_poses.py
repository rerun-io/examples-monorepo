"""Views of the synthetic room whose true cameras differ from the asked ones: the fit must find the true ones."""

import dataclasses

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from synthetic_scene import synthetic_scene

from studiorecon.view_poses import fit_cameras

VIEWS = 36


def wallpaper(scene, camera: int, frame: int) -> np.ndarray:
    """A picture with a random grey on every 9 cm cube of the walls, where SIFT finds points that differ; the people stay plain."""
    clip = scene.clip
    v, u = np.mgrid[: clip.sizes[camera][1], : clip.sizes[camera][0]]
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(clip.K[camera].double().numpy()).T
    pose = clip.world_T_cam[camera].double().numpy()
    cubes = np.floor((rays * scene.empty_depth_m[camera][..., None] @ pose[:3, :3].T + pose[:3, 3]) / 0.09 + 0.4).astype(int)
    grey = np.random.default_rng(1).integers(0, 256, (90, 90, 90), dtype=np.uint8)[tuple(np.moveaxis(cubes + 40, -1, 0))]
    rgb = np.repeat(grey[..., None], 3, axis=-1)
    people = scene.people.mask(camera)[frame].numpy()
    rgb[people] = clip.frames[camera][frame].numpy()[people]
    return rgb


def turn_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.linalg.norm(Rotation.from_matrix(a[:, :3, :3].swapaxes(1, 2) @ b[:, :3, :3]).as_rotvec(), axis=1))


def test_the_fit_finds_the_true_cameras_and_leaves_an_empty_view_alone() -> None:
    angles = tuple(2 * np.pi * (view + 0.5) / VIEWS for view in range(VIEWS))
    scene = synthetic_scene(cameras=4, frames=8, size=(480, 270), extra=angles)
    everything = scene.clip
    truth = everything.world_T_cam[4:].double().numpy()
    # The people stand elsewhere in the views than in the real pictures: a fit that uses them goes wrong.
    rgb = np.stack([wallpaper(scene, 4 + view, 7) for view in range(VIEWS)])
    ignored = np.stack([scene.people.mask(4 + view)[7].numpy() for view in range(VIEWS)])
    rgb[5] = 128
    real = [torch.from_numpy(wallpaper(scene, camera, 0))[None] for camera in range(4)]
    clip = dataclasses.replace(
        everything,
        camera_names=everything.camera_names[:4],
        frames=tuple(real),
        valid=everything.valid[:4],
        K=everything.K[:4],
        world_T_cam=everything.world_T_cam[:4],
        frame_indices=everything.frame_indices[:1],
    )
    people = np.stack([scene.people.mask(camera)[0].numpy() for camera in range(4)])

    # The drift of the generator: a turn and a move that change slowly along the ring.
    phase = np.arange(VIEWS)[:, None] / 6.0 + np.array([0.0, 1.0, 2.0])
    asked = truth.copy()
    asked[:, :3, :3] = truth[:, :3, :3] @ Rotation.from_rotvec(np.radians(0.8) * np.sin(phase)).as_matrix()
    asked[:, :3, 3] += 0.05 * np.cos(phase)

    fitted = fit_cameras(rgb, ignored, asked, everything.K[4:].double().numpy(), clip, people)

    others = np.arange(VIEWS) != 5
    moved = np.linalg.norm(fitted.world_T_cam[:, :3, 3] - truth[:, :3, 3], axis=1)[others]
    turned = turn_deg(fitted.world_T_cam, truth)[others]
    assert np.median(turn_deg(asked, truth)) > 0.5
    assert np.median(moved) < 0.006 and moved.max() < 0.02, moved
    assert np.median(turned) < 0.05 and turned.max() < 0.2, turned
    assert np.median(fitted.error_px[others]) < 0.5 and fitted.points[others].min() > 30
    np.testing.assert_array_equal(fitted.world_T_cam[5], asked[5])
    assert fitted.points[5] == 0 and np.isinf(fitted.error_px[5])
