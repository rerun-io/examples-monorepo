"""A person's body: a skin in a rest pose, a skeleton, and the pose of every frame. Linear blend skinning carries points of the
rest pose to a frame. No body model is loaded here: whoever fits the body hands over its rest skin, weights and joints."""

from dataclasses import dataclass

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor


@dataclass(frozen=True, slots=True)
class Body:
    """One person over the frames of a clip, metres, world axes."""

    person: int
    """The id of ``ClipPeople.people``."""
    rest_vertices: Float32[Tensor, "v 3"]
    """The skin of this person's own shape in the zero pose."""
    faces: Int64[Tensor, "f 3"]
    weights: Float32[Tensor, "v bones"]
    """How much every bone moves a vertex; each row sums to 1."""
    rest_joints: Float32[Tensor, "bones 3"]
    """Where the bones turn, in the zero pose."""
    parents: Int64[Tensor, " bones"]
    """The bone that carries each bone; a parent comes before its children, and the root has -1."""
    poses: Float32[Tensor, "frames bones 3"]
    """Turn of every bone against its parent, axis times angle."""
    places: Float32[Tensor, "frames 3"]
    """Added to the posed skin."""
    present: Bool[Tensor, " frames"]
    """Frames in which the fit found the person; the pose of the others means nothing."""

    def to(self, device: torch.device) -> "Body":
        """The same body with its numbers on ``device``."""
        return Body(
            person=self.person,
            rest_vertices=self.rest_vertices.to(device),
            faces=self.faces.to(device),
            weights=self.weights.to(device),
            rest_joints=self.rest_joints.to(device),
            parents=self.parents.to(device),
            poses=self.poses.to(device),
            places=self.places.to(device),
            present=self.present.to(device),
        )


@dataclass(frozen=True, slots=True)
class BoneMotion:
    """What every bone does to a point of the rest pose: ``rotations @ x + shifts``."""

    rotations: Float32[Tensor, "frames bones 3 3"]
    shifts: Float32[Tensor, "frames bones 3"]


@dataclass(frozen=True, slots=True)
class RestSamples:
    """Points spread evenly over a rest skin."""

    points: Float32[Tensor, "n 3"]
    normals: Float32[Tensor, "n 3"]
    weights: Float32[Tensor, "n bones"]


def axis_angle_to_matrix(turns: Float32[Tensor, "*batch 3"]) -> Float32[Tensor, "*batch 3 3"]:
    """Rotation matrices of axis-angle turns; smooth at zero."""
    x, y, z = turns.unbind(dim=-1)
    zero: Float32[Tensor, "*batch"] = torch.zeros_like(x)
    cross: Float32[Tensor, "*batch 3 3"] = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).unflatten(-1, (3, 3))
    squared: Float32[Tensor, "*batch"] = (turns * turns).sum(dim=-1)
    small: Bool[Tensor, "*batch"] = squared < 1e-6
    angle: Float32[Tensor, "*batch"] = torch.where(small, 1.0, squared).sqrt()
    first: Float32[Tensor, "*batch"] = torch.where(small, 1.0 - squared / 6.0, angle.sin() / angle)
    second: Float32[Tensor, "*batch"] = torch.where(small, 0.5 - squared / 24.0, (1.0 - angle.cos()) / (angle * angle))
    return torch.eye(3, device=turns.device, dtype=turns.dtype) + first[..., None, None] * cross + second[..., None, None] * (cross @ cross)


def matrix_to_quaternion(matrices: Float32[Tensor, "*batch 3 3"]) -> Float32[Tensor, "*batch 4"]:
    """Unit quaternions (wxyz, w not negative) of rotations, from the largest of the four candidates."""
    m: Float32[Tensor, "*batch 9"] = matrices.flatten(-2)
    xx, xy, xz, yx, yy, yz, zx, zy, zz = m.unbind(dim=-1)
    rows: Float32[Tensor, "*batch 4 4"] = torch.stack(
        [
            torch.stack([1.0 + xx + yy + zz, zy - yz, xz - zx, yx - xy], dim=-1),
            torch.stack([zy - yz, 1.0 + xx - yy - zz, xy + yx, xz + zx], dim=-1),
            torch.stack([xz - zx, xy + yx, 1.0 - xx + yy - zz, yz + zy], dim=-1),
            torch.stack([yx - xy, xz + zx, yz + zy, 1.0 - xx - yy + zz], dim=-1),
        ],
        dim=-2,
    )
    best: Int64[Tensor, "*batch"] = rows.diagonal(dim1=-2, dim2=-1).argmax(dim=-1)
    found: Float32[Tensor, "*batch 4"] = rows.take_along_dim(best[..., None, None], dim=-2).squeeze(-2)
    found = torch.where(found[..., :1] < 0.0, -found, found)
    return torch.nn.functional.normalize(found, dim=-1)


def bone_motion(
    rest_joints: Float32[Tensor, "#frames bones 3"] | Float32[Tensor, "bones 3"],
    parents: Int64[Tensor, " bones"],
    poses: Float32[Tensor, "frames bones 3"],
    places: Float32[Tensor, "frames 3"],
) -> BoneMotion:
    """Chain the bones of every frame from the root outwards, all bones of one distance from it at once. Rows of different people with
    the same skeleton can stand in for frames: then every row has rest joints of its own."""
    turns: Float32[Tensor, "frames bones 3 3"] = axis_angle_to_matrix(poses)
    rest: Float32[Tensor, "frames bones 3"] = rest_joints.expand(len(poses), -1, -1)
    above: list[int] = parents.tolist()
    depth: list[int] = []
    for parent in above:
        depth.append(0 if parent < 0 else depth[parent] + 1)
    where: list[tuple[int, int]] = [(0, 0)] * len(above)
    rotations: list[Float32[Tensor, "frames some 3 3"]] = []
    joints: list[Float32[Tensor, "frames some 3"]] = []
    order: list[int] = []
    for level in range(max(depth) + 1):
        bones: list[int] = [b for b, d in enumerate(depth) if d == level]
        for slot, bone in enumerate(bones):
            where[bone] = (level, slot)
        order += bones
        if level == 0:
            rotations.append(turns[:, bones])
            joints.append(rest[:, bones])
            continue
        carriers: list[int] = [above[b] for b in bones]
        slots: list[int] = [where[c][1] for c in carriers]
        carried: Float32[Tensor, "frames some 3 3"] = rotations[-1][:, slots]
        rotations.append(carried @ turns[:, bones])
        joints.append(joints[-1][:, slots] + (carried @ (rest[:, bones] - rest[:, carriers])[..., None]).squeeze(-1))
    back: list[int] = [order.index(b) for b in range(len(above))]
    world: Float32[Tensor, "frames bones 3 3"] = torch.cat(rotations, dim=1)[:, back]
    ends: Float32[Tensor, "frames bones 3"] = torch.cat(joints, dim=1)[:, back]
    return BoneMotion(rotations=world, shifts=ends + places[:, None] - (world @ rest[..., None]).squeeze(-1))


def move_points(
    points: Float32[Tensor, "n 3"], weights: Float32[Tensor, "n bones"], motion: BoneMotion, frame: int
) -> tuple[Float32[Tensor, "n 3"], Float32[Tensor, "n 4"]]:
    """Rest-pose points in one frame, and how far each has turned (unit quaternions, wxyz)."""
    rotations: Float32[Tensor, "n 3 3"] = torch.einsum("nb,bij->nij", weights, motion.rotations[frame])
    places: Float32[Tensor, "n 3"] = torch.einsum("nij,nj->ni", rotations, points) + weights @ motion.shifts[frame]
    bones: Float32[Tensor, "bones 4"] = matrix_to_quaternion(motion.rotations[frame])
    # The same turn has two signs: bring every bone to the side of the one that holds the point most.
    main: Float32[Tensor, "n 4"] = bones[weights.argmax(dim=1)]
    sides: Float32[Tensor, "n bones"] = torch.where(main @ bones.T < 0.0, -1.0, 1.0)
    return places, torch.nn.functional.normalize((weights * sides) @ bones, dim=-1)


def rest_samples(body: Body, count: int, seed: int) -> RestSamples:
    """Points drawn evenly by area on the rest skin, with its normals and weights."""
    corners: Float32[Tensor, "f 3 3"] = body.rest_vertices[body.faces]
    across: Float32[Tensor, "f 3"] = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    generator: torch.Generator = torch.Generator().manual_seed(seed)
    picked: Int64[Tensor, " n"] = torch.multinomial(across.norm(dim=-1).cpu(), count, replacement=True, generator=generator).to(body.faces.device)
    u: Float32[Tensor, "n 2"] = torch.rand(count, 2, generator=generator).to(corners.device)
    root: Float32[Tensor, " n"] = u[:, 0].sqrt()
    shares: Float32[Tensor, "n 3"] = torch.stack([1.0 - root, root * (1.0 - u[:, 1]), root * u[:, 1]], dim=-1)
    return RestSamples(
        points=torch.einsum("nk,nkc->nc", shares, corners[picked]),
        normals=torch.nn.functional.normalize(across[picked], dim=-1),
        weights=torch.einsum("nk,nkb->nb", shares, body.weights[body.faces[picked]]),
    )
