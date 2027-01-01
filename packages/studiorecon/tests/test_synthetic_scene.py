"""The synthetic scene is the truth of the other tests, so its own numbers must agree with each other."""

import numpy as np
from synthetic_scene import SyntheticScene, synthetic_scene


def test_joints_project_into_the_masks_and_behind_the_surface() -> None:
    scene: SyntheticScene = synthetic_scene()
    clip = scene.clip
    for camera in range(4):
        cam_T_world = np.linalg.inv(clip.world_T_cam[camera].numpy())
        for person in scene.people.people:
            local = scene.joints.xyz[person, 5] @ cam_T_world[:3, :3].T + cam_T_world[:3, 3]
            pixels = local @ clip.K[camera].numpy().T
            u, v = np.round(pixels[:, 0] / pixels[:, 2]).astype(int), np.round(pixels[:, 1] / pixels[:, 2]).astype(int)
            assert (scene.people.mask(camera)[5].numpy()[v, u]).all()
            own = scene.people.mask(camera, (person,))[5].numpy()[v, u]
            assert (local[own, 2] > scene.depth_m[camera, 5][v, u][own] - 0.02).all()


def test_the_empty_room_is_what_the_clip_shows_beside_the_people() -> None:
    scene: SyntheticScene = synthetic_scene()
    for camera in range(4):
        beside = ~scene.people.mask(camera)[0].numpy()
        assert beside.mean() > 0.7
        np.testing.assert_array_equal(scene.clip.frames[camera][0].numpy()[beside], scene.empty_rgb[camera][beside])
