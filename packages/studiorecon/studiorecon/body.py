"""A person's body: a skin in a rest pose, a skeleton, and the pose of every frame. Linear blend skinning carries points of the
rest pose to a frame. No body model is loaded here: whoever fits the body hands over its rest skin, weights and joints."""

import dataclasses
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
        numbers: dict[str, Tensor] = {f.name: getattr(self, f.name).to(device) for f in dataclasses.fields(self) if f.name != "person"}
        return dataclasses.replace(self, **numbers)


@dataclass(frozen=True, slots=True)
class BoneMotion:
    """What every bone does to a point of the rest pose: ``rotations @ x + shifts``."""

    rotations: Float32[Tensor, "frames bones 3 3"]
    shifts: Float32[Tensor, "frames bones 3"]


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
    depth: list[int] = []
    for parent in parents.tolist():
        depth.append(0 if parent < 0 else depth[parent] + 1)
    world: Float32[Tensor, "frames bones 3 3"] = turns
    ends: Float32[Tensor, "frames bones 3"] = rest
    for level in range(1, max(depth) + 1):
        bones: Int64[Tensor, " some"] = torch.tensor([bone for bone, d in enumerate(depth) if d == level], device=parents.device)
        above: Int64[Tensor, " some"] = parents[bones]
        carried: Float32[Tensor, "frames some 3 3"] = world[:, above]
        world = world.index_copy(1, bones, carried @ turns[:, bones])
        ends = ends.index_copy(1, bones, ends[:, above] + (carried @ (rest[:, bones] - rest[:, above])[..., None]).squeeze(-1))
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
