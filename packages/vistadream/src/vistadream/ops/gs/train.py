"""Fits the newest Gaussians to the frames; older ones are frozen."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Float, Int64
from torch import Tensor
from torchmetrics.functional.image import structural_similarity_index_measure

from vistadream.ops.gs.basic import Activated, Frame, Gaussian_Frame, Gaussian_Scene

OnIteration: TypeAlias = Callable[[int, Float[Tensor, ""]], None]
"""Gets the number of finished iterations and the loss, still on the GPU: reading it costs a wait."""
SSIM_WEIGHT: float = 0.2


@dataclass(frozen=True, slots=True)
class Target:
    """A frame on the GPU."""

    rgb: Float[Tensor, "h w 3"]
    compared: Int64[Tensor, " n_pixels"]
    """The pixels of the colour loss, as indices into the flattened picture."""
    intrinsic: Float[Tensor, "3 3"]
    cam_T_world: Float[Tensor, "4 4"]

    @classmethod
    def from_frame(cls, frame: Frame, device: str) -> "Target":
        return cls(
            rgb=torch.from_numpy(frame.rgb).to(device).nan_to_num(),
            compared=torch.from_numpy(np.flatnonzero(frame.inpaint)).to(device),
            intrinsic=torch.from_numpy(frame.camera.intrinsic).to(device),
            cam_T_world=torch.from_numpy(frame.camera.cam_T_world.astype(np.float32)).to(device),
        )


def rgb_loss(rendered: Float[Tensor, "h w 3"], target: Target) -> Float[Tensor, ""]:
    """Colour distance on the compared pixels, plus the structural distance of the whole picture."""
    rendered = rendered.nan_to_num()
    colour: Float[Tensor, ""] = F.smooth_l1_loss(rendered.reshape(-1, 3)[target.compared], target.rgb.reshape(-1, 3)[target.compared])
    similarity = structural_similarity_index_measure(rendered.permute(2, 0, 1)[None], target.rgb.permute(2, 0, 1)[None], data_range=1.0)
    assert isinstance(similarity, Tensor)
    return colour + SSIM_WEIGHT * (1.0 - similarity)


def fit(scene: Gaussian_Scene, iterations: int, on_iteration: OnIteration) -> None:
    """Fit the Gaussians that are not frozen yet to every frame, one random frame per iteration, then freeze them."""
    trained: list[Gaussian_Frame] = [gf for gf in scene.gaussian_frames if gf.xyz.requires_grad]
    with torch.no_grad():
        frozen: list[Activated] = [gf.activated() for gf in scene.gaussian_frames if not gf.xyz.requires_grad]
        if frozen:
            frozen = [Activated.joined(frozen)]
    targets: list[Target] = [Target.from_frame(frame, scene.device) for frame in scene.frames]
    # following https://github.com/pointrix-project/msplat
    optimizer: torch.optim.Adam = torch.optim.Adam(
        [
            {"params": [gf.xyz for gf in trained], "lr": 0.0001},
            {"params": [gf.rgb for gf in trained], "lr": 0.0005},
            {"params": [gf.scale for gf in trained], "lr": 0.005},
            {"params": [gf.opacity for gf in trained], "lr": 0.05},
            {"params": [gf.rotation for gf in trained], "lr": 0.001},
        ]
    )
    for iteration in range(1, iterations + 1):
        target: Target = targets[np.random.randint(0, len(targets))]
        height, width, _ = target.rgb.shape
        splats: Activated = Activated.joined([*frozen, *(gf.activated() for gf in trained)])
        rendered: Float[Tensor, "h w 3"] = splats.render(target.intrinsic, target.cam_T_world, width, height, "RGB")[0]
        loss: Float[Tensor, ""] = rgb_loss(rendered, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        on_iteration(iteration, loss.detach())
    for gf in trained:
        gf.freeze()
