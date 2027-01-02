"""What people hold: a straight rod found again from its pictures, its body, and the masks that only take what lies on it."""

from pathlib import Path

import cv2
import numpy as np
import torch
from scene_files import SEGMENT, write_scene_folder
from simplecv.run_record import start_run
from synthetic_scene import synthetic_scene

from studiorecon.body import bone_motion, move_points
from studiorecon.clip import read_clip, serve_clip
from studiorecon.contract import HELD_LAYER
from studiorecon.held import Rod, fit_rod, open_eyes, read_held, rod_body, rod_masks, write_held

BACK, TIP = -0.2, 0.9


def swing(frames: int) -> tuple[np.ndarray, np.ndarray]:
    """A hand at shoulder height that moves slowly, and a blade that turns 8 degrees a frame."""
    hand = np.stack([[0.1 + 0.01 * f, 0.0, 1.2] for f in range(frames)])
    angle = np.deg2rad(20 + 8 * np.arange(frames))
    return hand, np.stack([np.cos(angle) * 0.8, np.sin(angle) * 0.8, np.full(frames, 0.6)], axis=1)


def pictures(scene, hand: np.ndarray, way: np.ndarray, floor_line: bool) -> list[torch.Tensor]:
    """The finds per camera: the blade as a line of 3 px, and in every frame the same line on the floor."""
    found = []
    for K, pose in zip(scene.clip.K.double().numpy(), scene.clip.world_T_cam.double().numpy(), strict=True):
        images = []
        for h, w in zip(hand, way, strict=True):
            image = np.zeros((240, 320), np.uint8)
            lines = [(h + BACK * w, h + TIP * w)] + ([(np.array([-1.0, 0.6, 0.0]), np.array([0.9, 0.8, 0.0]))] if floor_line else [])
            for ends in lines:
                cam = (np.stack(ends) - pose[:3, 3]) @ pose[:3, :3]
                a, b = ((cam @ K.T)[:, :2] / cam[:, 2:]).round().astype(int).tolist()
                cv2.line(image, a, b, 1, 3)
            images.append(image > 0)
        found.append(torch.from_numpy(np.stack(images)))
    return found


def degrees(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.arccos(np.clip((a * b).sum(axis=-1), -1, 1)))


def test_the_rod_is_found_in_the_right_hand_with_its_length() -> None:
    scene = synthetic_scene(frames=12, size=(320, 240))
    hand, way = swing(12)
    nobody = [torch.zeros(12, 240, 320, dtype=torch.bool)] * 4
    off = hand + [0.02, -0.02, 0.01]  # a fitted hand is never exact
    rod = fit_rod(open_eyes(scene.clip, pictures(scene, hand, way, floor_line=True), nobody), 3, (hand + [0.0, 0.5, -0.4], off))
    assert rod is not None and rod.person == 3
    assert degrees(rod.ways, way).max() < 4.0
    ends = rod.places + rod.tip * rod.ways
    assert np.linalg.norm(ends - (hand + TIP * way), axis=1).max() < 0.08
    assert abs(rod.back - BACK) < 0.1


def test_empty_hands_hold_nothing() -> None:
    scene = synthetic_scene(frames=6, size=(320, 240))
    hand, _ = swing(6)
    nothing = [torch.zeros(6, 240, 320, dtype=torch.bool)] * 4
    assert fit_rod(open_eyes(scene.clip, nothing, nothing), 0, (hand, hand)) is None


def test_the_rods_body_goes_where_the_rod_goes_and_does_not_spin() -> None:
    hand, way = swing(12)
    body = rod_body(Rod(person=3, places=hand, ways=way, back=BACK, tip=TIP), torch.tensor([-1, 0, 1]))
    assert body.person == 103 and body.weights.shape[1] == 3
    motion = bone_motion(body.rest_joints, body.parents, body.poses, body.places)
    ends = torch.tensor([[BACK, 0.0, 0.0], [TIP, 0.0, 0.0]])
    for frame in (0, 7, 11):
        moved = move_points(ends, torch.eye(3)[[0, 0]], motion, frame)[0].numpy()
        np.testing.assert_allclose(moved, [hand[frame] + BACK * way[frame], hand[frame] + TIP * way[frame]], atol=1e-4)
    turns = motion.rotations[1:, 0] @ motion.rotations[:-1, 0].transpose(1, 2)
    angle = torch.rad2deg(torch.acos(((turns.diagonal(dim1=1, dim2=2).sum(dim=1) - 1) / 2).clamp(-1, 1))).numpy()
    np.testing.assert_allclose(angle, degrees(way[1:], way[:-1]), atol=0.1)  # no more than the blade itself turns


def test_only_what_lies_on_the_rod_is_held(tmp_path: Path) -> None:
    scene = synthetic_scene(frames=6, size=(320, 240))
    hand, way = swing(6)
    rod = Rod(person=1, places=hand, ways=way, back=BACK, tip=TIP)
    alone, with_floor = (pictures(scene, hand, way, floor_line=line) for line in (False, True))
    masks = rod_masks(scene.clip, with_floor, (rod,))
    for camera in range(4):
        blade, held = alone[camera], masks[camera] == 2
        assert float((blade & held).sum() / blade.sum()) > 0.99
        assert float((held & ~blade).sum() / held.sum()) < 0.2  # the floor's line where it meets the blade
    write_scene_folder(tmp_path, scene)
    with serve_clip(tmp_path, ()) as local:
        clip = read_clip(local, (0, 6))
    write_held(tmp_path, SEGMENT, clip, (rod,), masks, start_run("test", source=Path(__file__)))
    with serve_clip(tmp_path, (HELD_LAYER,)) as local:
        (stored,), images = read_held(local, clip)
    assert (stored.person, stored.back, stored.tip) == (1, BACK, TIP)
    np.testing.assert_allclose(stored.ways, way, atol=1e-6)
    np.testing.assert_allclose(stored.places, hand, atol=1e-6)
    for mine, theirs in zip(masks, images, strict=True):
        np.testing.assert_array_equal(mine, theirs)
