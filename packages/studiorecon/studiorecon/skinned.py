"""People as splats on a body: one set per person in the rest pose, carried to every frame by the skeleton (StudioRecon's people,
arXiv 2607.09125, section 3.3.2 and its appendix). Every frame of every input camera trains the same splats.

Differences from the paper that are on purpose: the splats start evenly over the skin instead of on its vertices, which crowd in
face and hands; a splat keeps the bone weights of its start point; and only the people's box of a picture is drawn, for speed.
"""

from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from gsplat import rasterization
from jaxtyping import Bool, Float32, Int64, UInt8
from serde import serde
from torch import Tensor, nn
from torchmetrics.functional.image.lpips import _LPIPS

from studiorecon.body import Body, BoneMotion, bone_motion, move_points, rest_samples

SH_DC: float = 0.28209479
BOX_STEP: int = 16
"""Boxes have sides that this divides."""


@serde
@dataclass(frozen=True, slots=True)
class SkinnedConfig:
    """The paper's numbers, but where a field says otherwise. What was measured: Sword without one input camera at a time."""

    steps: int = 3_000
    """One frame of one camera each. The paper has 10,000, its released configuration 5,000; the left-out camera gains nothing after 3,000."""
    splats: int = 27_000
    """Per person, about what the authors' mesh has after one split."""
    sh_degree: int = 2
    sh_every: int = 2_000
    """Steps between two degrees of the colour by direction."""
    lambda_ssim: float = 0.2
    """Structure; the plain colour difference has the rest."""
    lambda_lpips: float = 0.1
    lambda_mask: float = 0.01
    lambda_density: float = 0.1
    """Against half-clear pixels. The released code multiplies every other term by 10,000, so there it hardly acts."""
    lambda_pose: float = 0.0
    """Against jumps of the pose from frame to frame (squared radians and metres). The paper has 50, which drags fast people off their place:
    0.9 dB less in the left-out camera."""
    lr_places: tuple[float, float] = (1e-3, 2e-6)
    """First and last learning rate of the splats' places, metres. The authors multiply it by the cameras' distance from their centre."""
    scale_lr_places: float = 1.0
    """Factor on both."""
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
    time_from: int = 3_000
    """First step at which colour and opacity may change over time."""
    lambda_depth: float = 0.05
    """MoGe-2 depth, as open4dgs holds its people to it; not in the paper. It needs ``Film.depth``."""
    lambda_normal: float = 0.05
    box_margin_px: int = 24
    seed: int = 0


@dataclass(frozen=True, slots=True)
class Film:
    """Pictures of one camera over the clip, which may move. Best on the model's device."""

    pictures: UInt8[Tensor, "frames h w 3"]
    masks: Float32[Tensor, "frames h w"] | Bool[Tensor, "frames h w"]
    """Where ``people`` are; soft edges are allowed."""
    world_T_cam: Float32[Tensor, "frames 4 4"]
    K: Float32[Tensor, "frames 3 3"]
    """The first pixel's centre is at 0.5."""
    people: tuple[int, ...]
    """Who is in the pictures, as indices into ``SkinnedPeople.bodies``; the others are not drawn."""
    depth: Float32[Tensor, "frames h w"] | None = None
    normals: UInt8[Tensor, "frames h w 3"] | None = None
    """MoGe-2 depth and a model's normals, coded as ``open4dgs.prior.encode_normals`` does; both or neither."""


def between(controls: Float32[Tensor, "k *rest"], every: int, frames: int) -> Float32[Tensor, "frames *rest"]:
    """A value for every frame from one value every few frames, on straight lines."""
    at: Float32[Tensor, " frames"] = torch.arange(frames, device=controls.device) / every
    low: Int64[Tensor, " frames"] = at.long().clamp(max=len(controls) - 1)
    high: Int64[Tensor, " frames"] = (low + 1).clamp(max=len(controls) - 1)
    share: Float32[Tensor, "frames *rest"] = (at - low).reshape(-1, *([1] * (controls.ndim - 1)))
    return controls[low] * (1.0 - share) + controls[high] * share


class TimeColour(nn.Module):
    """Change of colour and opacity per splat and time: the paper's network (8 layers of 256, place and time as waves)."""

    def __init__(self) -> None:
        super().__init__()
        size: int = (3 + 1) * (1 + 2 * 10)
        self.first = nn.ModuleList([nn.Linear(size if i == 0 else 256, 256) for i in range(5)])
        self.last = nn.ModuleList([nn.Linear(256 + size if i == 0 else 256, 256) for i in range(3)])
        self.out = nn.Linear(256, 4)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, places: Float32[Tensor, "n 3"], time: float) -> tuple[Float32[Tensor, "n 3"], Float32[Tensor, " n"]]:
        x: Float32[Tensor, "n 4"] = torch.cat([places, torch.full_like(places[:, :1], time)], dim=1)
        waves: Float32[Tensor, "n k"] = (x[..., None] * 2.0 ** torch.arange(10, device=x.device)).flatten(1)
        given: Float32[Tensor, "n size"] = torch.cat([x, waves.sin(), waves.cos()], dim=1)
        h: Float32[Tensor, "n 256"] = given
        for layer in self.first:
            h = F.relu(layer(h))
        h = torch.cat([h, given], dim=1)
        for layer in self.last:
            h = F.relu(layer(h))
        change: Float32[Tensor, "n 4"] = torch.tanh(self.out(h))
        return change[:, :3], change[:, 3]


def direction_waves(d: Float32[Tensor, "n 3"]) -> Float32[Tensor, "n 8"]:
    """Real spherical harmonics of degree 1 and 2, as 3DGS orders them."""
    x, y, z = d.unbind(dim=1)
    return torch.stack(
        [
            -0.48860251 * y,
            0.48860251 * z,
            -0.48860251 * x,
            1.09254843 * x * y,
            -1.09254843 * y * z,
            0.31539157 * (3 * z * z - 1),
            -1.09254843 * x * z,
            0.54627422 * (x * x - y * y),
        ],
        dim=1,
    )


def turn_back(quats: Float32[Tensor, "n 4"], vectors: Float32[Tensor, "n 3"]) -> Float32[Tensor, "n 3"]:
    """Vectors in the axes that the turn ``quats`` (wxyz) started from."""
    w, u = quats[:, :1], -quats[:, 1:]
    cross: Float32[Tensor, "n 3"] = 2.0 * torch.linalg.cross(u, vectors)
    return vectors + w * cross + torch.linalg.cross(u, cross)


def multiply(a: Float32[Tensor, "n 4"], b: Float32[Tensor, "n 4"]) -> Float32[Tensor, "n 4"]:
    """Quaternion product: first ``b``, then ``a``."""
    aw, av, bw, bv = a[:, :1], a[:, 1:], b[:, :1], b[:, 1:]
    return torch.cat([aw * bw - (av * bv).sum(dim=1, keepdim=True), aw * bv + bw * av + torch.linalg.cross(av, bv)], dim=1)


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


class SkinnedPeople(nn.Module):
    """All people of a clip: their splats, and what was corrected on their skeletons."""

    def __init__(self, bodies: list[Body], config: SkinnedConfig, device: torch.device) -> None:
        super().__init__()
        self.config: SkinnedConfig = config
        self.bodies: list[Body] = [body.to(device) for body in bodies]
        self.frames: int = len(bodies[0].poses)
        samples = [rest_samples(b, config.splats, config.seed + b.person) for b in self.bodies]
        self.weights: list[Tensor] = [s.weights for s in samples]
        sizes = []
        for s in samples:  # a start size that closes the skin: the mean distance to the three nearest neighbours
            near = torch.cat([torch.cdist(part, s.points).topk(4, largest=False).values[:, 1:] for part in s.points.split(2048)])
            sizes.append(near.pow(2).mean(dim=1).sqrt().clamp(min=1e-4))
        count: int = config.splats * len(bodies)
        self.places = nn.Parameter(torch.cat([s.points for s in samples]))
        self.turns = nn.Parameter(torch.tensor([1.0, 0.0, 0.0, 0.0], device=device).repeat(count, 1))
        self.sizes = nn.Parameter(torch.cat(sizes).log()[:, None].repeat(1, 3))
        self.opacity = nn.Parameter(torch.full((count,), float(torch.logit(torch.tensor(0.1))), device=device))
        self.colour = nn.Parameter(torch.zeros(count, 3, device=device))
        self.colour_by_direction = nn.Parameter(torch.zeros(count, 8, 3, device=device))
        bones: int = self.bodies[0].poses.shape[1]
        controls = lambda every: (self.frames - 1 + every - 1) // every + 1  # noqa: E731
        self.root_change = nn.Parameter(torch.zeros(controls(config.root_every), len(bodies), 3, device=device))
        self.pose_change = nn.Parameter(torch.zeros(controls(config.pose_every), len(bodies), bones, 3, device=device))
        self.time_colour = TimeColour().to(device)
        self.degree: int = 0
        self.with_time: bool = False

    def at(self, frame: int) -> tuple[Float32[Tensor, "n 3"], Float32[Tensor, "n 4"], Bool[Tensor, " n"]]:
        """Places and turns of all splats in a frame, and which of them belong to somebody who is there."""
        roots, poses = (
            between(self.root_change, self.config.root_every, self.frames)[frame],
            between(self.pose_change, self.config.pose_every, self.frames)[frame],
        )
        motion: BoneMotion = bone_motion(
            torch.stack([b.rest_joints for b in self.bodies]),
            self.bodies[0].parents,
            torch.stack([b.poses[frame] for b in self.bodies]) + poses,
            torch.stack([b.places[frame] for b in self.bodies]) + roots,
        )
        places, turns, there = [], [], []
        for i, (body, weights, own) in enumerate(zip(self.bodies, self.weights, self.places.split(self.config.splats), strict=True)):
            moved = move_points(own, weights, motion, i)
            places.append(moved[0])
            turns.append(moved[1])
            there.append(body.present[frame].expand(len(own)))
        return torch.cat(places), torch.cat(turns), torch.cat(there)

    def render(
        self, world_T_cam: Float32[Tensor, "4 4"], K: Float32[Tensor, "3 3"], size_wh: tuple[int, int], frame: int, near_m: float = 0.01
    ) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w"]]:
        """Colour times opacity, and opacity, of what is further than ``near_m``. ``K`` has the first pixel's centre at 0.5."""
        colour, alpha, _ = self.draw(world_T_cam, K, size_wh, frame, near_m=near_m)
        return colour, alpha

    def splats(self, eye: Float32[Tensor, "3"], frame: int) -> "FrameOfSplats":
        """All splats in a frame, with the colours that they have from ``eye``; those of people who are not there are clear."""
        places, moved, there = self.at(frame)
        seen: Float32[Tensor, "n 3"] = turn_back(moved, F.normalize(places - eye, dim=1))
        colour: Float32[Tensor, "n 3"] = 0.5 + SH_DC * self.colour
        if self.degree:
            used: int = (self.degree + 1) ** 2 - 1
            colour = colour + torch.einsum("nk,nkc->nc", direction_waves(seen)[:, :used], self.colour_by_direction[:, :used])
        opacity: Float32[Tensor, " n"] = self.opacity.sigmoid()
        if self.with_time:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                change = self.time_colour(self.places.detach(), frame / max(self.frames - 1, 1))
            more_colour, more_opacity = change[0].float(), change[1].float()
            colour, opacity = colour + more_colour, (opacity + more_opacity).clamp(0.0, 1.0)
        return FrameOfSplats(places, multiply(moved, F.normalize(self.turns, dim=1)), self.sizes.exp(), opacity * there, colour.clamp(0.0, 1.0))

    def draw(
        self,
        world_T_cam: Float32[Tensor, "4 4"],
        K: Float32[Tensor, "3 3"],
        size_wh: tuple[int, int],
        frame: int,
        people: tuple[int, ...] | None = None,
        depth: bool = False,
        near_m: float = 0.01,
    ) -> tuple[Float32[Tensor, "h w 3"], Float32[Tensor, "h w"], Float32[Tensor, "h w"] | None]:
        """``render`` of some of the people and, when asked, the mean depth."""
        now: FrameOfSplats = self.splats(world_T_cam[:3, 3], frame)
        opacity: Float32[Tensor, " n"] = now.opacity
        if people is not None:
            drawn: Bool[Tensor, " people"] = torch.zeros(len(self.bodies), dtype=torch.bool, device=opacity.device)
            drawn[list(people)] = True
            opacity = opacity * drawn.repeat_interleave(self.config.splats)
        out, alpha, _ = rasterization(
            means=now.places, quats=now.turns, scales=now.sizes, opacities=opacity,
            colors=now.colour, viewmats=torch.linalg.inv(world_T_cam)[None], Ks=K[None],
            width=size_wh[0], height=size_wh[1], packed=False, render_mode="RGB+ED" if depth else "RGB", near_plane=near_m,
        )  # fmt: skip
        return out[0, ..., :3], alpha[0, ..., 0], out[0, ..., 3] if depth else None

    @torch.no_grad()
    def start_colours(self, films: list[Film], every: int = 4, cosine: float = 0.5) -> None:
        """Give every splat the mean colour that the films show at its start point; skin that none sees well gets its nearest seen neighbour's."""
        sums: Float32[Tensor, "n 3"] = torch.zeros_like(self.colour)
        times: Float32[Tensor, " n"] = torch.zeros(len(sums), device=sums.device)
        for film, frame, at, shown in self.sightings(films, every, cosine):
            sums[shown] += film.pictures[frame].to(sums.device)[at[shown, 1], at[shown, 0]].float() / 255.0
            times += shown
        own = [spread_colours(*parts) for parts in zip(*(v.split(self.config.splats) for v in (self.places, sums, times)), strict=True)]
        self.colour.copy_((torch.cat(own) - 0.5) / SH_DC)

    def sightings(self, films: list[Film], every: int, cosine: float) -> Iterator[tuple[Film, int, Int64[Tensor, "n 2"], Bool[Tensor, " n"]]]:
        """Per film and frame: the pixel of every splat's start point, and which of them that camera sees well. The points hide each other."""
        normals: Float32[Tensor, "n 3"] = torch.cat([rest_samples(b, self.config.splats, self.config.seed + b.person).normals for b in self.bodies])
        for frame in range(0, self.frames, every):
            places, moved, there = self.at(frame)
            ahead: Float32[Tensor, "n 3"] = turn_back(moved * torch.tensor([1.0, -1.0, -1.0, -1.0], device=moved.device), normals)
            for film in films:
                pose, lens, mask = film.world_T_cam[frame], film.K[frame], film.masks[frame]
                cam: Float32[Tensor, "n 3"] = (places - pose[:3, 3]) @ pose[:3, :3]
                at: Int64[Tensor, "n 2"] = ((cam @ lens.T)[:, :2] / cam[:, 2:]).floor().long()
                height, width = mask.shape
                inside: Bool[Tensor, " n"] = there & (cam[:, 2] > 0.1) & (at >= 0).all(dim=1) & (at[:, 0] < width) & (at[:, 1] < height)
                cell: Int64[Tensor, " n"] = (at[:, 1].clamp(0, height - 1) // 4) * (width // 4 + 1) + at[:, 0].clamp(0, width - 1) // 4
                front: Float32[Tensor, " cells"] = torch.full(((height // 4 + 1) * (width // 4 + 1),), torch.inf, device=cam.device)
                front.scatter_reduce_(0, cell[inside], cam[inside, 2], reduce="amin")
                facing: Float32[Tensor, " n"] = (F.normalize(pose[:3, 3] - places, dim=1) * ahead).sum(dim=1)
                shown: Bool[Tensor, " n"] = mask[at[:, 1].clamp(0, height - 1), at[:, 0].clamp(0, width - 1)] > 0.5
                yield film, frame, at, inside & shown & (facing > cosine) & (cam[:, 2] < front[cell] + 0.03)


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


def people_box(mask: Bool[Tensor, "h w"], margin: int) -> tuple[int, int, int, int] | None:
    """``x0, y0, x1, y1`` around the people with a margin, sides divisible by ``BOX_STEP``, inside the picture."""
    rows, columns = torch.nonzero(mask.any(dim=1)).flatten(), torch.nonzero(mask.any(dim=0)).flatten()
    if not len(rows):
        return None
    edges: list[int] = []
    for line, size in ((columns, mask.shape[1]), (rows, mask.shape[0])):
        low, high = int(line[0]) - margin, int(line[-1]) + 1 + margin
        length: int = min(max((high - low + BOX_STEP - 1) // BOX_STEP * BOX_STEP, 8 * BOX_STEP), size // BOX_STEP * BOX_STEP)
        low = min(max(low, 0), size - length)
        edges += [low, low + length]
    return edges[0], edges[2], edges[1], edges[3]


def train_skinned(
    model: SkinnedPeople,
    films: list[Film],
) -> None:
    """Train in place on the films."""
    from hexels_mojo.fused_ssim import fused_ssim_per_image

    config, device = model.config, model.places.device
    lpips = _LPIPS(net="vgg").to(device).eval().requires_grad_(False)

    def look(a: Float32[Tensor, "1 3 h w"], b: Float32[Tensor, "1 3 h w"]) -> Float32[Tensor, ""]:
        """LPIPS; its network runs in 16 bits, which makes it about three times as fast."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return lpips(a, b, normalize=True).float().mean()

    groups = [
        {"params": [model.places], "lr": config.lr_places[0] * config.scale_lr_places},
        {"params": [model.turns], "lr": config.lr_turns},
        {"params": [model.sizes], "lr": config.lr_sizes},
        {"params": [model.opacity], "lr": config.lr_opacity},
        {"params": [model.colour], "lr": config.lr_colour},
        {"params": [model.colour_by_direction], "lr": config.lr_colour / 20.0},
    ]
    splats = torch.optim.Adam(groups, eps=1e-15)
    skeleton = torch.optim.Adam([{"params": [model.root_change], "lr": config.lr_root}, {"params": [model.pose_change], "lr": config.lr_pose}])
    waves = torch.optim.Adam(model.time_colour.parameters(), lr=config.lr_places[0] * 5.0, eps=1e-15)
    generator: torch.Generator = torch.Generator().manual_seed(config.seed)
    torch.manual_seed(config.seed)
    boxes: dict[tuple[int, int], tuple[int, int, int, int]] = {
        (c, f): box
        for c, film in enumerate(films)
        for f in range(model.frames)
        if (box := people_box(film.masks[f] > 0.5, config.box_margin_px)) is not None
    }
    views: list[tuple[int, int]] = list(boxes)
    draws: list[tuple[int, int]] = []
    for step in range(1, config.steps + 1):
        if not draws:
            draws = [views[i] for i in torch.randperm(len(views), generator=generator).tolist()]
        camera, frame = draws.pop()
        film: Film = films[camera]
        share: float = min(step / config.lr_places_steps, 1.0)
        splats.param_groups[0]["lr"] = config.scale_lr_places * config.lr_places[0] ** (1.0 - share) * config.lr_places[1] ** share
        model.degree = min(step // config.sh_every, config.sh_degree)
        model.with_time = step > config.time_from
        x0, y0, x1, y1 = boxes[camera, frame]
        part = (frame, slice(y0, y1), slice(x0, x1))
        lens: Float32[Tensor, "3 3"] = film.K[frame].clone()
        lens[:2, 2] -= torch.tensor([x0, y0], device=device)
        mask: Float32[Tensor, "h w"] = film.masks[part].to(device).float()
        behind: Float32[Tensor, "3"] = torch.rand(3, device=device)
        target: Float32[Tensor, "h w 3"] = film.pictures[part].to(device).float() / 255.0 * mask[..., None] + behind * (1.0 - mask[..., None])
        held: bool = film.depth is not None and config.lambda_depth + config.lambda_normal > 0.0
        colour, alpha, depth = model.draw(film.world_T_cam[frame], lens, (x1 - x0, y1 - y0), frame, film.people, depth=held)
        drawn: Float32[Tensor, "h w 3"] = colour + behind * (1.0 - alpha[..., None])
        a, b = drawn.permute(2, 0, 1)[None], target.permute(2, 0, 1)[None]
        losses: dict[str, Tensor] = {
            "l1": (1.0 - config.lambda_ssim) * (a - b).abs().mean(),
            "ssim": config.lambda_ssim * (1.0 - fused_ssim_per_image(a.contiguous(), b.contiguous(), padding="same")[0]),
            "lpips": config.lambda_lpips * look(a.clamp(0.0, 1.0), b),
            "mask": config.lambda_mask * (alpha - mask).abs().mean(),
            "density": config.lambda_density * (0.313262 - torch.log(torch.exp(-alpha) + torch.exp(alpha - 1.0)).mean()),
        }
        if held:
            from open4dgs.prior import PriorConfig, decode_normals, prior_terms, static_valid

            assert film.depth is not None and film.normals is not None and depth is not None
            normal, valid = decode_normals(film.normals[part])
            rough: Float32[Tensor, "h w"] = film.depth[part]
            prior = PriorConfig().at_steps(config.steps)
            terms = prior_terms(depth, alpha, static_valid(mask, rough, prior) & valid, rough, normal, lens, step, prior)
            losses |= {
                "depth": config.lambda_depth * prior.ramp(step) * terms.depth,
                "normal": config.lambda_normal * prior.ramp(step) * terms.normal,
            }
        if step >= config.refine_from:
            whole = mask.numel() / (film.masks.shape[1] * film.masks.shape[2])  # the other terms are means over the box, the paper's over the picture
            roots, poses = between(model.root_change, config.root_every, model.frames), between(model.pose_change, config.pose_every, model.frames)
            jumps: Tensor = torch.stack(
                [
                    ((b.poses + poses[:, i]).diff(dim=0) ** 2).mean() + ((b.places + roots[:, i]).diff(dim=0) ** 2).mean()
                    for i, b in enumerate(model.bodies)
                ]
            ).sum()
            losses["pose"] = config.lambda_pose * jumps / whole
        loss: Tensor = torch.stack(list(losses.values())).sum()
        loss.backward()
        for optimizer, active in ((splats, True), (skeleton, step >= config.refine_from), (waves, model.with_time)):
            if active:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            length = model.root_change.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            model.root_change.mul_((config.max_root_m / length).clamp(max=1.0))
            model.pose_change.clamp_(-config.max_pose_rad, config.max_pose_rad)
