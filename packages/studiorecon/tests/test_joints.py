"""The joints: from poses in the cameras back to the synthetic people's true ones, and through the layer."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch
from posekit.models.sapiens import SapiensPoseConfig
from posekit.multiview_people.layer import LAYER
from posekit.predictions import BoxDetections, Keypoints2d
from posekit.skeletons import COCO_133
from scene_files import SEGMENT, write_scene_folder
from simplecv.run_record import read_run_record
from synthetic_scene import SyntheticScene, synthetic_scene

from studiorecon.clip import read_clip, serve_clip
from studiorecon.contract import JOINTS_LAYER, Joints
from studiorecon.joints import read_joints, triangulate_people, write_joints

ELBOW, WRIST, ANKLE = 7, 9, 15


def true_poses(scene: SyntheticScene) -> np.ndarray:
    """What a perfect pose network sees: ``[people, frames, cameras, 133, (x, y, score)]``."""
    cam_T_world = np.linalg.inv(scene.clip.world_T_cam.numpy().astype(np.float64))
    local = np.einsum("cij,ptkj->ptcki", cam_T_world[:, :3, :3], scene.joints.xyz) + cam_T_world[:, None, :3, 3]
    pixels = np.einsum("cij,ptckj->ptcki", scene.clip.K.numpy(), local)
    return np.concatenate([pixels[..., :2] / pixels[..., 2:], np.ones((*pixels.shape[:-1], 1))], axis=-1)


def miss_mm(found: Joints, truth: np.ndarray) -> np.ndarray:
    return np.linalg.norm(found.xyz - truth, axis=-1) * 1000.0


def test_true_poses_give_the_true_joints() -> None:
    scene = synthetic_scene(frames=4)
    joints = triangulate_people(scene.clip, (0, 1), true_poses(scene))
    assert joints.people == (0, 1) and joints.frame_indices.tolist() == [0, 1, 2, 3]
    assert miss_mm(joints, scene.joints.xyz).max() < 0.1  # intrinsics half a pixel off give 16 mm here
    assert joints.confidence.min() > 0.99


def test_a_person_in_one_camera_has_no_joints() -> None:
    scene = synthetic_scene(frames=4)
    poses = true_poses(scene)
    poses[1, :, 1:] = 0.0
    joints = triangulate_people(scene.clip, (0, 1), poses)
    assert np.isnan(joints.xyz[1]).all() and (joints.confidence[1] == 0.0).all()
    assert miss_mm(joints, scene.joints.xyz)[0].max() < 0.1


def test_a_jump_is_replaced_a_short_gap_bridged_and_a_long_gap_left_open() -> None:
    scene = synthetic_scene(frames=60)
    shifted = scene.joints.xyz.copy()
    shifted[0, 30, WRIST] += (0.0, 0.0, 1.0)  # every camera agrees on a wrist one metre too high
    poses = true_poses(dataclasses.replace(scene, joints=dataclasses.replace(scene.joints, xyz=shifted)))
    poses[0, 10:14, :, ANKLE, 2] = 0.0
    poses[0, 35:55, :, ANKLE, 2] = 0.0
    joints = triangulate_people(scene.clip, (0, 1), poses)
    miss = miss_mm(joints, scene.joints.xyz)
    assert miss[0, 30, WRIST] < 1.0 and 0.0 < joints.confidence[0, 30, WRIST] < 0.8
    assert miss[0, 10:14, ANKLE].max() < 1.0 and joints.confidence[0, 10:14, ANKLE].max() < 0.8
    assert np.isnan(joints.xyz[0, 35:55, ANKLE]).all() and (joints.confidence[0, 35:55, ANKLE] == 0.0).all()


def test_a_bridge_that_breaks_a_bone_is_not_kept() -> None:
    """A straight line over the gap of a turning forearm cuts through the elbow."""
    scene = synthetic_scene(frames=60)
    turning = scene.joints.xyz.copy()
    turning[0, :, ELBOW] = turning[0, :, WRIST] + (0.0, 0.0, 0.3)
    angle = np.pi * np.clip((np.arange(60) - 24) / 12, 0.0, 1.0)  # half a turn over the frames 24 to 36
    turning[0, :, WRIST] = turning[0, :, ELBOW] + 0.3 * np.stack([np.sin(angle), 0.0 * angle, -np.cos(angle)], axis=-1)
    poses = true_poses(dataclasses.replace(scene, joints=dataclasses.replace(scene.joints, xyz=turning)))
    poses[0, 25:36, :, WRIST, 2] = 0.0
    joints = triangulate_people(scene.clip, (0, 1), poses)
    assert np.isnan(joints.xyz[0, 28:33, WRIST]).all() and (joints.confidence[0, 28:33, WRIST] == 0.0).all()
    assert miss_mm(joints, turning)[0, :, ELBOW].max() < 1.0


class PerfectPose:
    """Stands in for the pose network: the true pose of the person whose mask has the given box in the given picture."""

    def __init__(self, scene: SyntheticScene) -> None:
        self.scene, self.poses = scene, true_poses(scene)
        self.pictures = torch.stack(scene.clip.frames).flatten(0, 1).short()

    def __call__(self, frames_rgb: torch.Tensor, detections: BoxDetections) -> Keypoints2d:
        found = []
        for box, index in zip(detections.xyxy.tolist(), detections.frame_indices.tolist(), strict=True):
            picture = int((self.pictures - frames_rgb[index].cpu().short()).abs().float().mean(dim=(1, 2, 3)).argmin())
            camera, frame = divmod(picture, len(self.scene.clip.frame_indices))
            for person in self.scene.people.people:
                v, u = torch.nonzero(self.scene.people.mask(camera, (person,))[frame], as_tuple=True)
                if box == [u.min(), v.min(), u.max() + 1, v.max() + 1]:
                    found.append(self.poses[person, frame, camera])
        assert len(found) == detections.num_detections, "a box that is nobody's mask"
        pose = torch.from_numpy(np.stack(found)).float()
        return Keypoints2d(xy=pose[..., :2], scores=pose[..., 2], frame_indices=detections.frame_indices, skeleton=COCO_133)


@pytest.mark.integration
def test_the_layer_gives_the_joints_of_the_people_to_reconstruct(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scene = synthetic_scene(frames=20, size=(320, 240))  # more frames than one pose call takes
    write_scene_folder(tmp_path, scene, doubtful=(0,))
    monkeypatch.setattr(SapiensPoseConfig, "setup", lambda self: PerfectPose(scene))
    write_joints(tmp_path, SEGMENT)
    with serve_clip(tmp_path, (LAYER, JOINTS_LAYER)) as local:
        joints = read_joints(local, read_clip(local, (4, 20), step=3))
        assert read_run_record(local.dataset, SEGMENT, JOINTS_LAYER).wall_s > 0.0
        with pytest.raises(ValueError, match=r"nothing in .*people.* at the frames \[20, 21"):
            read_joints(local, dataclasses.replace(read_clip(local, (4, 20)), frame_indices=torch.arange(10, 26)))
    assert joints.people == (1,) and joints.frame_indices.tolist() == [4, 7, 10, 13, 16, 19]
    assert miss_mm(joints, scene.joints.xyz[1:, 4:20:3]).max() < 1.0
