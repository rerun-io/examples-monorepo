"""The synthetic people of `synthetic_scene` as bodies: an ellipsoid skin on one bone that walks along."""

import numpy as np
import torch
from synthetic_scene import RADII, SyntheticScene, _centres

from studiorecon.body import Body


def synthetic_bodies(scene: SyntheticScene) -> tuple[Body, ...]:
    frames = len(scene.clip.frame_indices)
    rings, around = 24, 32
    up = np.linspace(0, np.pi, rings)
    turn = np.linspace(0, 2 * np.pi, around, endpoint=False)
    skin = np.stack([np.outer(np.sin(up), np.cos(turn)), np.outer(np.sin(up), np.sin(turn)), np.outer(np.cos(up), np.ones(around))], -1).reshape(-1, 3) * RADII
    cells = [(r * around + k, r * around + (k + 1) % around) for r in range(rings - 1) for k in range(around)]
    faces = np.array([t for a, b in cells for t in ((a, a + around, b), (b, a + around, b + around))])
    walk = np.stack([_centres(frame) for frame in range(frames)])
    return tuple(
        Body(
            person=person,
            rest_vertices=torch.from_numpy(skin).float(),
            faces=torch.from_numpy(faces),
            weights=torch.ones(len(skin), 1),
            rest_joints=torch.zeros(1, 3),
            parents=torch.tensor([-1]),
            poses=torch.zeros(frames, 1, 3),
            places=torch.from_numpy(walk[:, person]).float(),
            present=torch.ones(frames, dtype=torch.bool),
        )
        for person in (0, 1)
    )
