from typing import Literal

import numpy as np
from jaxtyping import Float

from vistadream.ops.gs.basic import Gaussian_Scene

from .basic import Traj_Base
from .rot import Rot
from .spiral import Spiral
from .wobble import Wobble


def generate_trajectory(scene: Gaussian_Scene, nframes: int) -> Float[np.ndarray, "n_frames 4 4"]:
    """
    Generate camera trajectory for rendering.

    Args:
        scene: Gaussian scene containing trajectory type and parameters
        nframes: Number of frames to generate

    Returns:
        Float[np.ndarray, "n_frames 4 4"]: Camera trajectory as transformation matrices
            in cam_T_world format (world-to-camera transformations).
    """
    method: Literal["rot", "wobble", "spiral"] = scene.traj_type
    runner: Traj_Base
    if method == "rot":
        runner = Rot(scene, nframes)
    elif method == "wobble":
        runner = Wobble(scene, nframes)
    else:
        runner = Spiral(scene, nframes)
    return runner()
