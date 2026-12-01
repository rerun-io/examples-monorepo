import numpy as np
import torch

from handtrack.eval.coco_segment import coco_labels
from handtrack.geometry.camera import CameraRig
from handtrack.geometry.letterbox import letterbox_for
from handtrack.labels.validity import HandLabel


def test_coco_labels_label_valid_hands_and_drop_unusable_frames() -> None:
    rig = CameraRig(names=("/world/rig_00/cam_00",), image_size=torch.tensor([[640.0, 480.0]]), cam_from_rig=torch.eye(4)[None],
                    focal=torch.tensor([[500.0, 500.0]]), principal=torch.tensor([[320.0, 240.0]]), fisheye62=None)
    letterboxes = (letterbox_for(640, 480, None),)
    offsets = torch.linspace(-0.05, 0.05, 21)
    hand = torch.stack([offsets, offsets.flip(0), torch.full((21,), 0.5)], dim=-1)  # 21 points 0.5 m in front of the camera
    points = hand[None, None].repeat(2, 2, 1, 1)
    valid = torch.tensor([[True, False], [True, True]])
    usable = torch.tensor([True, False])

    labels = coco_labels(rig, letterboxes, torch.eye(4)[None].repeat(2, 1, 1), points, valid, usable)

    assert torch.isfinite(labels.landmarks[0, 0]).all() and torch.isnan(labels.landmarks[0, 1]).all()
    assert labels.labelled[:, 0].tolist() == [[True, False], [True, True]]
    assert labels.hand_label[0, 0].tolist() == [int(HandLabel.PRESENT), int(HandLabel.ABSENT)]
    assert labels.image_valid[:, 0].tolist() == [True, False]
    assert labels.projection.visible[0, 0, 0] == 21
    assert np.array_equal(labels.rows, [0, 1]) and torch.isnan(labels.contact_mm).all()
    assert torch.allclose(labels.projection.pixels[0, 0, 0, 10], torch.tensor([320.0, 240.0]))
