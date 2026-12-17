"""Holdout RGB renderer for direct gsplat evaluation."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from gsplat import rasterization
from jaxtyping import Float32

from gauss_surf.train_gsplat.cache import RasterCamera


@dataclass(frozen=True, slots=True)
class RenderOutput:
    """Rendered RGB image from one camera."""

    rgb_hw3: Float32[torch.Tensor, "h w 3"]
    """Composited sRGB image clamped to [0, 1]."""


def render_splats(
    splats: torch.nn.ParameterDict | dict[str, torch.Tensor],
    camera: RasterCamera,
    *,
    sh_degree: int = 3,
    background_3: Float32[torch.Tensor, "3"],
) -> RenderOutput:
    """Render native-resolution RGB and alpha for holdout evaluation with gsplat 1.6."""
    device: torch.device = splats["means"].device
    viewmat_144: Float32[torch.Tensor, "1 4 4"] = camera.viewmat_44.to(device).unsqueeze(0)
    intrinsics_133: Float32[torch.Tensor, "1 3 3"] = camera.K_33.to(device).unsqueeze(0)
    quats_n4: Float32[torch.Tensor, "n 4"] = F.normalize(splats["quats"], dim=-1)
    scales_n3: Float32[torch.Tensor, "n 3"] = torch.exp(splats["scales"])
    opacity_n: Float32[torch.Tensor, "n"] = torch.sigmoid(splats["opacities"]).reshape(-1)
    colors_nk3: Float32[torch.Tensor, "n k 3"] = torch.cat((splats["sh0"], splats["shN"]), dim=1)
    rendered_1hw3: torch.Tensor
    alpha_1hw1: torch.Tensor
    rendered_1hw3, alpha_1hw1, _info = rasterization(
        means=splats["means"],
        quats=quats_n4,
        scales=scales_n3,
        opacities=opacity_n,
        colors=colors_nk3,
        viewmats=viewmat_144,
        Ks=intrinsics_133,
        width=camera.width,
        height=camera.height,
        packed=False,
        render_mode="RGB",
        sh_degree=sh_degree,
        sparse_grad=False,
        absgrad=False,
        rasterize_mode="classic",
    )
    rgb_hw3: Float32[torch.Tensor, "h w 3"] = (rendered_1hw3[0] + (1.0 - alpha_1hw1[0]) * background_3).clamp(0.0, 1.0)
    return RenderOutput(rgb_hw3=rgb_hw3)
