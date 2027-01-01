"""The people of a clip, read from the layer that posekit writes."""

import dataclasses
from pathlib import Path

import pytest
import torch
from posekit.multiview_people.layer import LAYER
from scene_files import write_scene_folder
from synthetic_scene import synthetic_scene

from studiorecon.clip import read_clip, serve_clip
from studiorecon.masks import read_people, read_people_masks


@pytest.mark.integration
def test_ids_come_back_on_the_clips_frames_and_a_doubtful_person_is_left_out(tmp_path: Path) -> None:
    scene = synthetic_scene(cameras=3, frames=8)
    write_scene_folder(tmp_path, scene, doubtful=(1,))
    with serve_clip(tmp_path, (LAYER,)) as local:
        people = read_people_masks(local, read_clip(local, (2, 8), step=2))
        assert read_people(local) == ((0,), {1: 4})
    assert people.people == (0,)
    for camera, truth in enumerate(scene.people.ids):
        torch.testing.assert_close(people.ids[camera], truth[2:8:2])
        assert torch.equal(people.mask(camera), truth[2:8:2] > 0)  # anybody: the doubtful person covers the room too
        assert torch.equal(people.mask(camera, people.people), truth[2:8:2] == 1)


@pytest.mark.integration
def test_a_frame_without_masks_is_refused(tmp_path: Path) -> None:
    scene = synthetic_scene(cameras=2, frames=8)
    write_scene_folder(tmp_path, scene)
    with serve_clip(tmp_path, (LAYER,)) as local:
        clip = read_clip(local, (0, 8))
        late = dataclasses.replace(clip, frame_indices=clip.frame_indices + 4)
        with pytest.raises(ValueError, match="no mask at frame 8"):
            read_people_masks(local, late)


@pytest.mark.integration
def test_masks_of_another_image_size_are_refused(tmp_path: Path) -> None:
    scene = synthetic_scene(cameras=2, frames=4)
    write_scene_folder(tmp_path, scene)
    small = synthetic_scene(cameras=2, frames=4, size=(80, 60))
    with serve_clip(tmp_path, (LAYER,)) as local, pytest.raises(ValueError, match="size"):
        read_people_masks(local, small.clip)
