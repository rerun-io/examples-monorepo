"""The scene: views (:class:`Frame`), the Gaussians made from them (:class:`Gaussian_Frame`), and all of them together."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import gsplat as gs
import numpy as np
import torch
import torch.nn.functional as F
from gsplat_rust_renderer.gaussians3d import SH_C0
from jaxtyping import Bool, Float, Float32, Int64, UInt8
from monopriors.depth_utils import depth_to_points
from numpy import ndarray
from torch import Tensor, nn


@dataclass(frozen=True, slots=True)
class Camera:
    """A pinhole camera, without its picture."""

    H: int
    W: int
    intrinsic: Float32[ndarray, "3 3"]
    cam_T_world: Float[ndarray, "4 4"]


@dataclass(slots=True)
class Frame:
    """What a camera sees, rendered or painted."""

    camera: Camera
    rgb: Float32[ndarray, "h w 3"]
    """In 0-1."""
    dpt: Float32[ndarray, "h w"]
    """Distance along the camera's axis, in the scene's units; 0 where nothing was rendered."""
    inpaint: Bool[ndarray, "h w"]
    """The holes of a rendered view. Training compares a frame with the splats here."""
    inpaint_wo_edge: Bool[ndarray, "h w"]
    """The pixels that become splats: the holes without the occlusion edges."""


@dataclass(frozen=True, slots=True)
class Gaussian_Frame:
    """The Gaussians of one frame, one per pixel, as the parameters that training changes."""

    xyz: Float[Tensor, "n_splats 3"]
    rgb: Float[Tensor, "n_splats 3"]
    """Logit of the colour."""
    scale: Float[Tensor, "n_splats 3"]
    """Logarithm of the standard deviations."""
    opacity: Float[Tensor, " n_splats"]
    """Logit of the opacity."""
    rotation: Float[Tensor, "n_splats 4"]
    """Quaternion, wxyz, not normalised."""

    @classmethod
    def from_frame(cls, frame: Frame, device: Literal["cuda", "cpu"]) -> "Gaussian_Frame":
        """One splat per ``inpaint_wo_edge`` pixel, at the pixel's depth and as large as the pixel there."""
        camera: Camera = frame.camera
        kept: Bool[ndarray, "h w"] = frame.inpaint_wo_edge
        if kept.sum() < 3:  # nothing to add: a row of pixels keeps the parameters from being empty
            kept = np.zeros_like(kept)
            kept[0] = True
        world_T_cam: Float32[ndarray, "4 4"] = np.linalg.inv(camera.cam_T_world).astype(np.float32)
        xyz: Float32[ndarray, "h w 3"] = depth_to_points(frame.dpt[None], camera.intrinsic, world_T_cam[:3, :3], world_T_cam[:3, 3])
        scale: Float32[ndarray, "n_splats 1"] = (frame.dpt[kept] / camera.intrinsic[0, 0] / np.sqrt(2)).astype(np.float32)[:, None]
        count: int = int(kept.sum())
        return cls(
            xyz=nn.Parameter(torch.from_numpy(xyz[kept]).to(device)),
            # eps: a black or white pixel would be infinite, without a gradient
            rgb=nn.Parameter(torch.logit(torch.from_numpy(frame.rgb[kept]).to(device), eps=1e-6)),
            scale=nn.Parameter(torch.from_numpy(scale).to(device).log().repeat(1, 3)),
            opacity=nn.Parameter(torch.full((count,), 0.8, device=device).logit()),
            rotation=nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(count, 1)),
        )

    def activated(self) -> "Activated":
        return Activated(
            means=self.xyz, scales=self.scale.exp(), quats=F.normalize(self.rotation, dim=1), opacities=self.opacity.sigmoid(), colors=self.rgb.sigmoid()
        )

    def freeze(self) -> None:
        for parameter in (self.xyz, self.rgb, self.scale, self.opacity, self.rotation):
            parameter.requires_grad_(False)


@dataclass(frozen=True, slots=True)
class Activated:
    """Gaussians as gsplat's rasterizer takes them."""

    means: Float[Tensor, "n_splats 3"]
    scales: Float[Tensor, "n_splats 3"]
    quats: Float[Tensor, "n_splats 4"]
    """Unit length, wxyz."""
    opacities: Float[Tensor, " n_splats"]
    colors: Float[Tensor, "n_splats 3"]

    @classmethod
    def joined(cls, parts: list["Activated"]) -> "Activated":
        return cls(
            means=torch.cat([part.means for part in parts]),
            scales=torch.cat([part.scales for part in parts]),
            quats=torch.cat([part.quats for part in parts]),
            opacities=torch.cat([part.opacities for part in parts]),
            colors=torch.cat([part.colors for part in parts]),
        )

    def render(
        self, intrinsic: Float[Tensor, "3 3"], cam_T_world: Float[Tensor, "4 4"], width: int, height: int, mode: Literal["RGB", "RGB+ED"]
    ) -> tuple[Float[Tensor, "h w channels"], Float[Tensor, "h w"]]:
        """The picture (with ``RGB+ED``, the expected depth as its fourth channel) and its alpha."""
        rendered, alpha, _ = gs.rasterization(
            means=self.means,
            scales=self.scales,
            quats=self.quats,
            opacities=self.opacities,
            colors=self.colors,
            Ks=intrinsic[None],
            viewmats=cam_T_world[None],
            width=width,
            height=height,
            near_plane=0.01,
            render_mode=mode,
        )
        return rendered[0], alpha[0, :, :, 0]


@dataclass(frozen=True, slots=True)
class Splats:
    """Splats in Rerun's conventions (``rr.GaussianSplats3D``)."""

    centers: Float32[ndarray, "n_splats 3"]
    scales: Float32[ndarray, "n_splats 3"]
    """Standard deviations in scene units (the parameters store their logarithm)."""
    quaternions_xyzw: Float32[ndarray, "n_splats 4"]
    """Unit length; gsplat stores wxyz."""
    colors_rgba: UInt8[ndarray, "n_splats 4"]
    """Alpha is the splat's opacity."""


@dataclass(frozen=True, slots=True)
class StoredSplats:
    """The whole scene on the CPU, in the form a 3DGS PLY stores. One set: a viewer sorts splats within an entity only."""

    means: Float[Tensor, "n_splats 3"]
    log_scales: Float[Tensor, "n_splats 3"]
    quaternions_wxyz: Float[Tensor, "n_splats 4"]
    logit_opacities: Float[Tensor, " n_splats"]
    rgb: Float[Tensor, "n_splats 3"]
    """In 0-1; the PLY holds it as a spherical-harmonics coefficient."""

    def __len__(self) -> int:
        return len(self.means)

    def preview(self, max_rows: int) -> Splats:
        """At most ``max_rows`` of the splats in Rerun's conventions, each enlarged to cover those left out around it."""
        rows: int = min(max_rows, len(self))
        picked: Int64[Tensor, " n_rows"] = torch.randperm(len(self), generator=torch.Generator().manual_seed(0))[:rows]  # every k-th would show stripes
        rgba: Float[Tensor, "n_rows 4"] = torch.cat([self.rgb[picked], torch.sigmoid(self.logit_opacities[picked, None])], dim=1)
        return Splats(
            centers=self.means[picked].numpy(),
            scales=(self.log_scales[picked].exp() * (len(self) / rows) ** 0.5).numpy(),
            quaternions_xyzw=torch.roll(self.quaternions_wxyz[picked], shifts=-1, dims=1).numpy(),
            colors_rgba=(rgba * 255.0 + 0.5).to(torch.uint8).numpy(),
        )


def hole_mask(alpha: Float32[ndarray, "h w"]) -> Bool[ndarray, "h w"]:
    """Where a render shows the background, without specks and with a margin."""
    kernel: UInt8[ndarray, "5 5"] = np.ones((5, 5), np.uint8)
    holes: UInt8[ndarray, "h w"] = (np.around(alpha) < 0.5).astype(np.uint8)
    return cv2.dilate(cv2.erode(holes, kernel, iterations=1), kernel, iterations=3) > 0


class Gaussian_Scene:
    """Every frame so far and its Gaussians."""

    def __init__(self) -> None:
        self.frames: list[Frame] = []
        self.gaussian_frames: list[Gaussian_Frame] = []
        self.device: Literal["cuda", "cpu"] = "cuda" if torch.cuda.is_available() else "cpu"
        # The camera path (vistadream.ops.trajs).
        self.traj_type: Literal["rot", "wobble", "spiral"] = "spiral"
        self.traj_min_percentage: int = 5
        self.traj_max_percentage: int = 50
        self.traj_forward_ratio: float = 0.3
        self.traj_backward_ratio: float = 0.4

    def add_trainable_frame(self, frame: Frame) -> None:
        self.frames.append(frame)
        self.gaussian_frames.append(Gaussian_Frame.from_frame(frame, self.device))

    @torch.no_grad()
    def activated(self) -> Activated:
        """All Gaussians as they are now, to render several views from."""
        return Activated.joined([gaussians.activated() for gaussians in self.gaussian_frames])

    @torch.no_grad()
    def stored(self) -> StoredSplats:
        """A copy of all Gaussians on the CPU."""
        frames: list[Gaussian_Frame] = self.gaussian_frames
        return StoredSplats(
            means=torch.cat([gf.xyz for gf in frames]).cpu(),
            log_scales=torch.cat([gf.scale for gf in frames]).cpu(),
            quaternions_wxyz=F.normalize(torch.cat([gf.rotation for gf in frames]), dim=1).cpu(),
            logit_opacities=torch.cat([gf.opacity for gf in frames]).cpu(),
            rgb=torch.cat([gf.rgb for gf in frames]).sigmoid().cpu(),
        )


@torch.no_grad()
def render_rgb(splats: Activated, camera: Camera) -> UInt8[ndarray, "h w 3"]:
    """The scene's picture from ``camera``."""
    rgb: Float[Tensor, "h w 3"] = _render(splats, camera, "RGB")[0]
    return (rgb.clamp(0.0, 1.0) * 255).to(torch.uint8).cpu().numpy()


@torch.no_grad()
def render_frame(splats: Activated, camera: Camera) -> Frame:
    """The scene's picture, depth and holes from ``camera``."""
    rgbd, alpha = _render(splats, camera, "RGB+ED")
    picture: Float32[ndarray, "h w 4"] = rgbd.cpu().numpy()
    holes: Bool[ndarray, "h w"] = hole_mask(alpha.cpu().numpy())
    return Frame(camera=camera, rgb=picture[..., :3], dpt=picture[..., 3], inpaint=holes, inpaint_wo_edge=holes)


def _render(splats: Activated, camera: Camera, mode: Literal["RGB", "RGB+ED"]) -> tuple[Float[Tensor, "h w channels"], Float[Tensor, "h w"]]:
    intrinsic: Float[Tensor, "3 3"] = torch.from_numpy(camera.intrinsic).to(splats.means)
    return splats.render(intrinsic, torch.from_numpy(camera.cam_T_world).to(splats.means), camera.W, camera.H, mode)


def save_ply(splats: StoredSplats, path: Path) -> None:
    """Write a standard 3DGS PLY (colour in the DC term only)."""
    gs.export_splats(
        means=splats.means,
        scales=splats.log_scales,
        quats=splats.quaternions_wxyz,
        opacities=splats.logit_opacities,
        sh0=((splats.rgb - 0.5) / SH_C0)[:, None],
        shN=torch.zeros(len(splats), 0, 3),
        format="ply",
        save_to=str(path),
    )
