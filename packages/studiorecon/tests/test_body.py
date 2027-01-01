"""A body moves its skin: points follow the bones, and a rest-pose point set comes out where the posed body is."""

import numpy as np
import pytest
import torch

from studiorecon.body import Body, BoneMotion, bone_motion, move_points, rest_samples


def arm(bends_deg: list[float]) -> Body:
    """Two bones along x, each 1 m: a shoulder at the origin and an elbow at x = 1 that bends about z. The skin is a strip with one
    row of points per bone end; the upper half hangs on the shoulder, the lower on the elbow."""
    vertices = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.1, 0.0], [1.0, 0.0, 0.0], [1.0, 0.1, 0.0], [2.0, 0.0, 0.0], [2.0, 0.1, 0.0]])
    poses = torch.zeros(len(bends_deg), 2, 3)
    poses[:, 1, 2] = torch.deg2rad(torch.tensor(bends_deg))
    return Body(
        person=0,
        rest_vertices=vertices,
        faces=torch.tensor([[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]]),
        weights=torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]),
        rest_joints=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        parents=torch.tensor([-1, 0]),
        poses=poses,
        places=torch.tensor([[0.0, 0.0, 5.0]]).expand(len(bends_deg), 3).clone(),
        present=torch.ones(len(bends_deg), dtype=torch.bool),
    )


def test_the_hand_follows_a_bent_elbow_and_the_upper_arm_stays() -> None:
    body = arm([0.0, 90.0])
    motion: BoneMotion = bone_motion(body.rest_joints, body.parents, body.poses, body.places)
    places, turns = move_points(body.rest_vertices, body.weights, motion, 1)
    np.testing.assert_allclose(places[0], [0.0, 0.0, 5.0], atol=1e-6)
    np.testing.assert_allclose(places[4], [1.0, 1.0, 5.0], atol=1e-6)  # the hand was at x = 2; the elbow turned it up
    np.testing.assert_allclose(places[5], [0.9, 1.0, 5.0], atol=1e-6)
    np.testing.assert_allclose(turns[4], [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], atol=1e-6)  # wxyz, a quarter turn about z
    np.testing.assert_allclose(turns[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)


def test_the_first_frame_is_the_rest_pose_at_its_place() -> None:
    body = arm([0.0, 90.0])
    places, _ = move_points(body.rest_vertices, body.weights, bone_motion(body.rest_joints, body.parents, body.poses, body.places), 0)
    np.testing.assert_allclose(places, body.rest_vertices.numpy() + [0.0, 0.0, 5.0], atol=1e-6)


def test_a_point_between_two_bones_turns_half_way() -> None:
    body = arm([90.0])
    _, turns = move_points(torch.tensor([[1.0, 0.0, 0.0]]), torch.tensor([[0.5, 0.5]]), bone_motion(body.rest_joints, body.parents, body.poses, body.places), 0)
    angle = 2 * np.degrees(np.arccos(float(turns[0, 0])))
    assert angle == pytest.approx(45.0, abs=1e-3)


def test_samples_lie_on_the_skin_and_carry_its_weights() -> None:
    samples = rest_samples(arm([0.0]), 4000, seed=0)
    assert torch.allclose(samples.weights.sum(dim=1), torch.ones(4000))
    assert samples.points[:, 2].abs().max() == 0.0
    beyond = samples.points[:, 0] > 1.0
    assert 0.45 < float(beyond.float().mean()) < 0.55  # by area: half the strip
    assert torch.allclose(samples.weights[beyond, 1], torch.ones(int(beyond.sum())))
    assert samples.normals[:, 2].abs().min() == 1.0


def test_two_people_at_once_move_as_each_alone() -> None:
    """Different arms, in one call: a longer upper arm puts the bent hand further out."""
    short, long = arm([90.0]), arm([30.0])
    rest = torch.stack([short.rest_joints, long.rest_joints * 1.5])
    both = bone_motion(rest, short.parents, torch.cat([short.poses, long.poses]), torch.cat([short.places, long.places]))
    for row, body in enumerate((short, long)):
        alone = bone_motion(rest[row], body.parents, body.poses, body.places)
        np.testing.assert_allclose(both.rotations[row], alone.rotations[0], atol=1e-6)
        np.testing.assert_allclose(both.shifts[row], alone.shifts[0], atol=1e-6)
    hand, _ = move_points(torch.tensor([[2.5, 0.0, 0.0]]), torch.tensor([[0.0, 1.0]]), both, 1)
    np.testing.assert_allclose(hand[0], [1.5 + np.cos(np.pi / 6), 0.5, 5.0], atol=1e-6)
