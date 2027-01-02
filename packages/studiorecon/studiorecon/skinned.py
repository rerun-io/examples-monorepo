"""People as splats on a body: one set per person in the rest pose, carried to every frame by the skeleton (StudioRecon's people,
arXiv 2607.09125, section 3.3.2 and its appendix). Every frame of every input camera trains the same splats.

Differences from the paper that are on purpose: the splats start evenly over the skin instead of on its vertices, which crowd in
face and hands; a splat keeps the bone weights of its start point; only the people's box of a picture is drawn, for speed; nothing holds
the pose back from frame to frame (the paper's pull drags fast people off their place: 0.9 dB less in the left-out camera); and the
colour does not change over time.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from gsplat import rasterization
from jaxtyping import Bool, Float32, Int64, UInt8
from open4dgs.body_init import SurfaceSamples, sample_surface, surface_normals, surface_points
from open4dgs.evaluate import mask_box
from open4dgs.prior import PriorConfig, decode_normals, prior_terms, static_valid
from open4dgs.trigs_adapter import GSPLAT_NEAR_M
from serde import serde
from torch import Tensor, nn
from torchmetrics.functional.image.lpips import _LPIPS
from trigs.math.quaternion import quaternion_conjugate, quaternion_multiply

from studiorecon.body import Body, BoneMotion, bone_motion, move_points

SH_DC: float = 0.28209479
SH_1: float = 0.48860251
BOX_STEP: int = 16
"""Boxes have sides that this divides, so that they come in few sizes; only the whole side of a picture may be another number."""


@serde
@dataclass(frozen=True, slots=True)
class SkinnedConfig:
    """The paper's numbers, but where a field says otherwise. What was measured: Sword without one input camera at a time."""

    steps: int = 3_000
    """One frame of one camera each. The paper has 10,000, its released configuration 5,000; the left-out camera gains nothing after 3,000."""
    splats: int = 27_000
    """Per person, about what the authors' mesh has after one split."""
    direction_from: int = 2_000
    """First step at which the colour may depend on the direction it is seen from. The paper adds a second degree after as many steps again."""
    lambda_ssim: float = 0.2
    """Structure; the plain colour difference has the rest."""
    lambda_lpips: float = 0.1
    lambda_mask: float = 0.01
    lambda_density: float = 0.1
    """Against half-clear pixels. The released code multiplies every other term by 10,000, so there it hardly acts."""
    lr_places: tuple[float, float] = (1e-3, 2e-6)
    """First and last learning rate of the splats' places, metres. The authors multiply it by the cameras' distance from their centre."""
    lr_places_steps: int = 6_000
    lr_turns: float = 1e-3
    lr_sizes: float = 5e-3
    lr_opacity: float = 5e-2
    lr_colour: float = 2.5e-3
    refine_from: int = 100
    """First step at which the skeleton is corrected."""
    lr_root: float = 1e-4
    lr_pose: float = 3e-5
    root_every: int = 8
    """Frames between two corrections of a person's place; straight lines between them. From the released code."""
    pose_every: int = 24
    max_root_m: float = 0.12
    max_pose_rad: float = 0.25
    lambda_depth: float = 0.05
    """MoGe-2 depth, as open4dgs holds its people to it; not in the paper."""
    lambda_normal: float = 0.05
    box_margin_px: int = 24
    held: bool = False
    """Whether the run was asked for what the people hold (``people_on_bodies``); the training is the same."""
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Film:
    """What one camera, which stands still, shows of the people over the clip; on the model's device."""

    pictures: UInt8[Tensor, "frames h w 3"]
    masks: Bool[Tensor, "frames h w"]
    """Where the people of the model are, in the frames in which they have a body."""
    world_T_cam: Float32[Tensor, "4 4"]
    K: Float32[Tensor, "3 3"]
    """The first pixel's centre is at 0.5."""
    depth: Float32[Tensor, "frames h w"]
    normals: UInt8[Tensor, "frames h w 3"]
    """MoGe-2 depth and normals, coded as ``open4dgs.prior.encode_normals`` does."""


@dataclass(frozen=True, slots=True)
class FrameOfSplats:
    """Splats of one frame as the rasterizer takes them, coloured for one camera."""

    places: Float32[Tensor, "n 3"]
    turns: Float32[Tensor, "n 4"]
    """Unit quaternions, wxyz."""
    sizes: Float32[Tensor, "n 3"]
    """Standard deviations, metres."""
    opacity: Float32[Tensor, " n"]
    colour: Float32[Tensor, "n 3"]


def rasterize(
    splats: FrameOfSplats, viewmat: Float32[Tensor, "4 4"], K: Float32[Tensor, "3 3"], size_wh: tuple[int, int], near_m: float, depth: bool = False
) -> tuple[Float32[Tensor, "h w c"], Float32[Tensor, "h w 1"]]:
    """Colour times opacity, with the mean depth as a fourth channel when asked, and opacity, of what is further than ``near_m``."""
    out, alpha, _ = rasterization(
        means=splats.places, quats=splats.turns, scales=splats.sizes, opacities=splats.opacity, colors=splats.colour,
        viewmats=viewmat[None], Ks=K[None], width=size_wh[0], height=size_wh[1],
        packed=False, render_mode="RGB+ED" if depth else "RGB", near_plane=near_m,
    )  # fmt: skip
    return out[0], alpha[0]


class SkinnedPeople(nn.Module):
    """All people of a clip: their splats, and what was corrected on their skeletons."""

    def __init__(self, bodies: list[Body], config: SkinnedConfig, device: torch.device) -> None:
        super().__init__()
        self.config: SkinnedConfig = config
        self.bodies: list[Body] = [body.to(device) for body in bodies]
        self.frames: int = len(bodies[0].poses)
        places, sizes = [], []
        self.normals: list[Tensor] = []
        """Of the skin where each splat starts, rest pose."""
        self.weights: list[Tensor] = []
        for body in self.bodies:
            samples: SurfaceSamples = sample_surface(body.rest_vertices, body.faces, config.splats, config.seed + body.person)
            points: Float32[Tensor, "n 3"] = surface_points(body.rest_vertices, body.faces, samples)
            places.append(points)
            self.normals.append(surface_normals(body.rest_vertices, body.faces, samples))
            corners: Float32[Tensor, "n 3 bones"] = body.weights[body.faces[samples.faces.to(device)]]
            self.weights.append(torch.einsum("nk,nkb->nb", samples.barycentric.to(device), corners))
            # A start size that closes the skin: the mean distance to the three nearest neighbours.
            near = torch.cat([torch.cdist(part, points).topk(4, largest=False).values[:, 1:] for part in points.split(2048)])
            sizes.append(near.pow(2).mean(dim=1).sqrt().clamp(min=1e-4))
        count: int = config.splats * len(bodies)
        self.places = nn.Parameter(torch.cat(places))
        self.turns = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(count, 1))
        self.sizes = nn.Parameter(torch.cat(sizes).log()[:, None].repeat(1, 3))
        self.opacity = nn.Parameter(torch.full((count,), math.log(0.1 / 0.9), device=device))
        self.colour = nn.Parameter(torch.zeros(count, 3, device=device))
        self.colour_by_direction = nn.Parameter(torch.zeros(count, 3, 3, device=device))
        roots, poses = (math.ceil((self.frames - 1) / every) + 1 for every in (config.root_every, config.pose_every))
        self.root_change = nn.Parameter(torch.zeros(roots, len(bodies), 3, device=device))
        self.pose_change = nn.Parameter(torch.zeros(poses, len(bodies), len(bodies[0].parents), 3, device=device))

    def at(self, frame: int) -> tuple[Float32[Tensor, "n 3"], Float32[Tensor, "n 4"], Bool[Tensor, " n"]]:
        """Places and turns of all splats in a frame, and which of them belong to somebody who is there."""
        motion: BoneMotion = bone_motion(
            torch.stack([b.rest_joints for b in self.bodies]),
            self.bodies[0].parents,
            torch.stack([b.poses[frame] for b in self.bodies]) + between(self.pose_change, self.config.pose_every, self.frames)[frame],
            torch.stack([b.places[frame] for b in self.bodies]) + between(self.root_change, self.config.root_every, self.frames)[frame],
        )
        own: tuple[Tensor, ...] = self.places.split(self.config.splats)
        places, turns = zip(*(move_points(own[i], weights, motion, i) for i, weights in enumerate(self.weights)), strict=True)
        there: Bool[Tensor, " n"] = torch.stack([b.present[frame] for b in self.bodies]).repeat_interleave(self.config.splats)
        return torch.cat(places), torch.cat(turns), there

    def splats(self, eye: Float32[Tensor, "3"], frame: int) -> FrameOfSplats:
        """All splats in a frame, with the colours that they have from ``eye``; those of people who are not there are clear."""
        places, moved, there = self.at(frame)
        x, y, z = turn_back(moved, F.normalize(places - eye, dim=1)).unbind(dim=1)
        waves: Float32[Tensor, "n 3"] = SH_1 * torch.stack([-y, z, -x], dim=1)  # spherical harmonics of degree 1, as 3DGS orders them
        colour: Float32[Tensor, "n 3"] = 0.5 + SH_DC * self.colour + torch.einsum("nk,nkc->nc", waves, self.colour_by_direction)
        turns: Float32[Tensor, "n 4"] = quaternion_multiply(moved, F.normalize(self.turns, dim=1))
        return FrameOfSplats(places, turns, self.sizes.exp(), self.opacity.sigmoid() * there, colour.clamp(0.0, 1.0))

    @torch.no_grad()
    def start_colours(self, films: list[Film], every: int = 4, cosine: float = 0.5) -> None:
        """Give every splat the mean colour that the films show at its start point, where the camera sees it well; the points hide each other.
        Skin that no camera sees well gets its nearest seen neighbour's."""
        sums: Float32[Tensor, "n 3"] = torch.zeros_like(self.colour)
        times: Float32[Tensor, " n"] = torch.zeros(len(sums), device=sums.device)
        for frame in range(0, self.frames, every):
            places, moved, there = self.at(frame)
            ahead: Float32[Tensor, "n 3"] = turn_back(quaternion_conjugate(moved), torch.cat(self.normals))
            for film in films:
                eye: Float32[Tensor, "3"] = film.world_T_cam[:3, 3]
                cam: Float32[Tensor, "n 3"] = (places - eye) @ film.world_T_cam[:3, :3]
                x, y = ((cam @ film.K.T)[:, :2] / cam[:, 2:]).floor().long().unbind(dim=1)
                height, width = film.masks.shape[1:]
                inside: Bool[Tensor, " n"] = there & (cam[:, 2] > 0.1) & (x >= 0) & (x < width) & (y >= 0) & (y < height)
                x, y = x.clamp(0, width - 1), y.clamp(0, height - 1)
                cell: Int64[Tensor, " n"] = (y // 4) * (width // 4 + 1) + x // 4
                front: Float32[Tensor, " cells"] = torch.full(((height // 4 + 1) * (width // 4 + 1),), torch.inf, device=cam.device)
                front.scatter_reduce_(0, cell[inside], cam[inside, 2], reduce="amin")
                facing: Float32[Tensor, " n"] = (F.normalize(eye - places, dim=1) * ahead).sum(dim=1)
                shown: Bool[Tensor, " n"] = inside & film.masks[frame, y, x] & (facing > cosine) & (cam[:, 2] < front[cell] + 0.03)
                sums[shown] += film.pictures[frame, y[shown], x[shown]].float() / 255.0
                times += shown
        own = [spread_colours(*parts) for parts in zip(*(v.split(self.config.splats) for v in (self.places, sums, times)), strict=True)]
        self.colour.copy_((torch.cat(own) - 0.5) / SH_DC)


def train_skinned(model: SkinnedPeople, films: list[Film]) -> None:
    """Train in place on the films, one frame of one of them per step.

    Raises:
        ValueError: If no film shows the people in any frame.
    """
    config: SkinnedConfig = model.config
    boxes: dict[tuple[int, int], tuple[int, int, int, int]] = {
        (camera, frame): box
        for camera, film in enumerate(films)
        for frame in range(model.frames)
        if (box := people_box(film.masks[frame], config.box_margin_px)) is not None
    }
    if not boxes:
        raise ValueError(f"no camera shows any of the people {[body.person for body in model.bodies]} in a frame in which they have a body")
    lpips = _LPIPS(net="vgg").to(model.places.device).eval().requires_grad_(False)
    groups = [
        {"params": [model.places], "lr": config.lr_places[0]},
        {"params": [model.turns], "lr": config.lr_turns},
        {"params": [model.sizes], "lr": config.lr_sizes},
        {"params": [model.opacity], "lr": config.lr_opacity},
        {"params": [model.colour], "lr": config.lr_colour},
        {"params": [model.colour_by_direction], "lr": config.lr_colour / 20.0},
    ]
    splats = torch.optim.Adam(groups, eps=1e-15)
    skeleton = torch.optim.Adam([{"params": [model.root_change], "lr": config.lr_root}, {"params": [model.pose_change], "lr": config.lr_pose}])
    torch.manual_seed(config.seed)
    for step, (camera, frame) in zip(range(1, config.steps + 1), shuffled(list(boxes), config.seed), strict=False):
        share: float = min(step / config.lr_places_steps, 1.0)
        splats.param_groups[0]["lr"] = config.lr_places[0] ** (1.0 - share) * config.lr_places[1] ** share
        model.colour_by_direction.requires_grad_(step >= config.direction_from)
        view_loss(model, films[camera], frame, boxes[camera, frame], step, lpips).backward()
        splats.step()
        if step >= config.refine_from:
            skeleton.step()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            length: Float32[Tensor, "k people 1"] = model.root_change.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            model.root_change.mul_((config.max_root_m / length).clamp(max=1.0))
            model.pose_change.clamp_(-config.max_pose_rad, config.max_pose_rad)


def view_loss(model: SkinnedPeople, film: Film, frame: int, box: tuple[int, int, int, int], step: int, lpips: nn.Module) -> Float32[Tensor, ""]:
    """How far the people's box of one picture is from what the model draws there, both before one random colour."""
    from hexels_mojo.fused_ssim import fused_ssim_per_image

    config: SkinnedConfig = model.config
    x0, y0, x1, y1 = box
    part = (frame, slice(y0, y1), slice(x0, x1))
    K: Float32[Tensor, "3 3"] = film.K.clone()
    K[:2, 2] -= torch.tensor([x0, y0], device=K.device)
    now: FrameOfSplats = model.splats(film.world_T_cam[:3, 3], frame)
    out, alpha = rasterize(now, torch.linalg.inv(film.world_T_cam), K, (x1 - x0, y1 - y0), GSPLAT_NEAR_M, depth=True)
    mask: Float32[Tensor, "h w 1"] = film.masks[part].float()[..., None]
    behind: Float32[Tensor, "3"] = torch.rand(3, device=K.device)
    a: Float32[Tensor, "1 3 h w"] = (out[..., :3] + behind * (1.0 - alpha)).permute(2, 0, 1)[None].contiguous()
    b: Float32[Tensor, "1 3 h w"] = (film.pictures[part].float() / 255.0 * mask + behind * (1.0 - mask)).permute(2, 0, 1)[None].contiguous()
    with torch.autocast("cuda", dtype=torch.bfloat16):  # about three times as fast
        look: Float32[Tensor, ""] = lpips(a.clamp(0.0, 1.0), b, normalize=True).float().mean()
    prior: PriorConfig = PriorConfig().at_steps(config.steps)
    normals, valid = decode_normals(film.normals[part])
    trusted: Bool[Tensor, "h w"] = static_valid(mask[..., 0], film.depth[part], prior) & valid
    terms = prior_terms(out[..., 3], alpha[..., 0], trusted, film.depth[part], normals, K, step, prior)
    return (
        (1.0 - config.lambda_ssim) * (a - b).abs().mean()
        + config.lambda_ssim * (1.0 - fused_ssim_per_image(a, b, padding="same")[0])
        + config.lambda_lpips * look
        + config.lambda_mask * (alpha - mask).abs().mean()
        + config.lambda_density * (0.313262 - torch.log(torch.exp(-alpha) + torch.exp(alpha - 1.0)).mean())
        + prior.ramp(step) * (config.lambda_depth * terms.depth + config.lambda_normal * terms.normal)
    )


def shuffled(views: list[tuple[int, int]], seed: int) -> Iterator[tuple[int, int]]:
    """The views in a random order, again and again, each time in another one."""
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    while True:
        yield from (views[i] for i in reversed(torch.randperm(len(views), generator=generator).tolist()))


def people_box(mask: Bool[Tensor, "h w"], margin: int) -> tuple[int, int, int, int] | None:
    """``x0, y0, x1, y1`` around the people with a margin: sides of a multiple of ``BOX_STEP``, or the whole side of the picture."""
    tight: tuple[int, int, int, int] | None = mask_box(mask, pad=0.0)
    if tight is None:
        return None
    edges: list[tuple[int, int]] = []
    for low, high, size in ((tight[0], tight[2], mask.shape[1]), (tight[1], tight[3], mask.shape[0])):
        length: int = min(max(math.ceil((high - low + 2 * margin) / BOX_STEP), 8) * BOX_STEP, size)
        start: int = min(max(low - margin, 0), size - length)
        edges.append((start, start + length))
    return edges[0][0], edges[1][0], edges[0][1], edges[1][1]


def between(controls: Float32[Tensor, "k *rest"], every: int, frames: int) -> Float32[Tensor, "frames *rest"]:
    """A value for every frame from one value every few frames, on straight lines."""
    at: Float32[Tensor, " frames"] = torch.arange(frames, device=controls.device) / every
    low: Int64[Tensor, " frames"] = at.long().clamp(max=len(controls) - 1)
    high: Int64[Tensor, " frames"] = (low + 1).clamp(max=len(controls) - 1)
    share: Float32[Tensor, "frames *rest"] = (at - low).reshape(-1, *([1] * (controls.ndim - 1)))
    return controls[low] * (1.0 - share) + controls[high] * share


def turn_back(quats: Float32[Tensor, "n 4"], vectors: Float32[Tensor, "n 3"]) -> Float32[Tensor, "n 3"]:
    """Vectors in the axes that the turn ``quats`` (wxyz) started from."""
    w, u = quats[:, :1], -quats[:, 1:]
    cross: Float32[Tensor, "n 3"] = 2.0 * torch.linalg.cross(u, vectors)
    return vectors + w * cross + torch.linalg.cross(u, cross)


def spread_colours(points: Float32[Tensor, "n 3"], sums: Float32[Tensor, "n 3"], times: Float32[Tensor, " n"]) -> Float32[Tensor, "n 3"]:
    """Mean colours of points that were seen ``times`` times; a point never seen takes its nearest seen neighbour's, grey when there is none."""
    seen: Bool[Tensor, " n"] = times > 0
    if not seen.any():
        return torch.full_like(sums, 0.5)
    colours: Float32[Tensor, "n 3"] = sums / times.clamp(min=1.0)[:, None]
    if not seen.all():
        nearest = torch.cat([torch.cdist(part, points[seen]).argmin(dim=1) for part in points[~seen].split(2048)])
        colours[~seen] = colours[seen][nearest]
    return colours
