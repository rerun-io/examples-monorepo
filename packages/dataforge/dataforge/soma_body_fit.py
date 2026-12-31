"""SOMA-X bodies fitted to posed SMPL-X meshes (upstream's ``PoseInversion``): the fit half of a body's ``soma`` layer.

The source's own betas are the SOMA-X identity (``identity_model_type="smplx"``), so only the pose is fitted: the SMPL-X mesh is
carried to SOMA-X's low topology, inverted there and posed again at XLO (``dataforge.soma_body`` says what the errors mean).

Importable only where SOMA-X is installed (the ``dataforge-soma-x`` environments).
"""

from collections.abc import Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import no_type_check

import numpy as np
import soma.fitting.pose_inversion as pose_inversion
import torch
import warp as wp
from jaxtyping import Float, Float32, Float64, Int, Int64, UInt32
from numpy import ndarray
from scipy.spatial.transform import Rotation
from soma.body import SOMALayer, SOMAPoseOutput
from torch import Tensor

from dataforge.smplx_body import PosedBatch
from dataforge.soma_body import (
    JOINT_PAIRS,
    REGIONS,
    SMPLX_JOINT_REGION,
    ErrorStats,
    Region,
    SomaBodyFit,
    SomaSkeleton,
    joint_errors_mm,
    smplx_vertex_regions,
)
from dataforge.soma_x import soma_x_snapshot

SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "SMPLX/*")
"""The pinned files the ``smplx`` identity reads (no pose correctives)."""
FIT_LOD: str = "low"
"""Same error as mid, a quarter of the vertices. ``PoseInversion`` cannot build its own low layer (py-soma-x 0.3.0 imports a
module that is gone), so the layer it gets is low already."""
LOD: str = "xlo"
DAMPING: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
"""Extra damping of a system Cholesky refuses, as a fraction of its mean diagonal, tried in order."""
BINS_PER_MM: int = 50
"""Resolution of the percentiles: 0.02 mm."""
MAX_BIN_MM: int = 1000


def solve_normal_equations(JtJ: Float[Tensor, "b n n"], rhs: Float[Tensor, "b n"]) -> Float[Tensor, "b n"]:
    """Solve each symmetric positive definite system by Cholesky; one it refuses, or solves to a non-finite step, is tried again
    with more damping (``DAMPING``), and one no damping saves gets a zero step, which the caller's line search leaves in place.

    Upstream's batched LU (``torch.linalg.solve_ex``) raises on the CPU ("Pivots given to lu_solve ...").
    """
    solution: Float[Tensor, "b n"] = torch.zeros_like(rhs)
    left: Int64[Tensor, "k"] = torch.arange(len(JtJ), device=JtJ.device)
    scale: Float[Tensor, "b"] = JtJ.diagonal(dim1=-2, dim2=-1).abs().mean(dim=-1)
    eye: Float[Tensor, "n n"] = torch.eye(JtJ.shape[-1], dtype=JtJ.dtype, device=JtJ.device)
    for damping in (0.0, *DAMPING):
        system: Float[Tensor, "k n n"] = JtJ[left] if damping else JtJ
        if damping:
            system = system + eye * (scale[left] * damping)[:, None, None]
        factor, info = torch.linalg.cholesky_ex(system)
        step: Float[Tensor, "k n"] = torch.cholesky_solve(rhs[left].unsqueeze(-1), factor).squeeze(-1)
        good: Tensor = (info == 0) & torch.isfinite(step).all(dim=-1)
        solution[left[good]] = step[good]
        left = left[~good]
        if not len(left):
            break
    return solution


@contextmanager
def cholesky_steps() -> Generator[None]:
    """Upstream's ``PoseInversion`` with ``solve_normal_equations`` as its solver, while the context is open."""
    upstream = pose_inversion._solve_lie_gn_normal_equations
    pose_inversion._solve_lie_gn_normal_equations = solve_normal_equations
    try:
        yield
    finally:
        pose_inversion._solve_lie_gn_normal_equations = upstream


@no_type_check  # Warp's argument annotations are arrays, not types: beartype rejects them, also on the kernel object a decorator would leave
def _nearest(meshes: wp.array(dtype=wp.uint64), points: wp.array2d(dtype=wp.vec3), distance: wp.array2d(dtype=wp.float32)):
    row, column = wp.tid()
    point = points[row, column]
    hit = wp.mesh_query_point_no_sign(meshes[row], point, 1.0e6)
    distance[row, column] = wp.length(point - wp.mesh_eval_position(meshes[row], hit.face, hit.u, hit.v))


NEAREST: wp.Kernel = wp.kernel(_nearest, enable_backward=False)  # pyrefly: ignore[bad-assignment]  # Warp types the bare call as its decorator form


class SurfaceDistance:
    """Distance of points to the nearest point of a mesh that keeps its triangles and moves: one BVH per row of a batch, refitted."""

    def __init__(self, faces: Int[Tensor, "f 3"]) -> None:
        wp.init()
        self.indices: Tensor = faces.to(dtype=torch.int32).contiguous().reshape(-1)
        self.meshes: list[wp.Mesh] = []

    def __call__(self, points: Float32[Tensor, "b p 3"], vertices: Float32[Tensor, "b v 3"]) -> Float32[Tensor, "b p"]:
        for row in range(len(vertices)):
            corners: wp.array = wp.from_torch(vertices[row].contiguous(), dtype=wp.vec3)  # pyrefly: ignore[bad-assignment]
            if row == len(self.meshes):
                self.meshes.append(wp.Mesh(points=wp.clone(corners), indices=wp.from_torch(self.indices, dtype=wp.int32)))  # pyrefly: ignore[bad-argument-type]
            else:
                wp.copy(self.meshes[row].points, corners)
                self.meshes[row].refit()
        distance: Float32[Tensor, "b p"] = torch.empty(points.shape[:2], dtype=torch.float32, device=points.device)
        device: wp.Device = wp.device_from_torch(points.device)
        ids: wp.array = wp.array([mesh.id for mesh in self.meshes[: len(vertices)]], dtype=wp.uint64, device=device)
        wp.launch(
            NEAREST, dim=tuple(points.shape[:2]), device=device,
            inputs=[ids, wp.from_torch(points.contiguous(), dtype=wp.vec3)], outputs=[wp.from_torch(distance)],
        )  # fmt: skip
        return distance


class RegionErrors:
    """Per-vertex errors by region: the mean of each row, and mean, p95 and worst over everything, without keeping them all."""

    def __init__(self, regions: Int64[Tensor, "v"]) -> None:
        self.members: list[Int64[Tensor, "m"]] = [torch.nonzero(regions == index).flatten() for index in range(len(REGIONS))]
        self.rows: list[Float32[ndarray, "b 4"]] = []
        self.counts: Float64[Tensor, "4 bins"] = torch.zeros(len(REGIONS), MAX_BIN_MM * BINS_PER_MM, dtype=torch.float64, device=regions.device)
        self.totals: Float64[Tensor, "4"] = torch.zeros(len(REGIONS), dtype=torch.float64, device=regions.device)
        self.worst: Float64[Tensor, "4"] = torch.zeros(len(REGIONS), dtype=torch.float64, device=regions.device)

    def add(self, errors_mm: Float32[Tensor, "b v"]) -> None:
        means: list[Float32[Tensor, "b"]] = []
        for index, member in enumerate(self.members):
            part: Float32[Tensor, "b m"] = errors_mm[:, member]
            means.append(part.mean(dim=1))
            self.counts[index] += torch.histc(part.clamp(max=MAX_BIN_MM), bins=self.counts.shape[1], min=0, max=MAX_BIN_MM).double()
            self.totals[index] += part.double().sum()
            self.worst[index] = torch.maximum(self.worst[index], part.max().double())
        self.rows.append(torch.stack(means, dim=1).cpu().numpy())

    def stats(self) -> dict[Region, ErrorStats]:
        """p95 is the upper edge of its 0.02 mm bin."""
        number: Float64[Tensor, "4"] = self.counts.sum(dim=1)
        reached: Tensor = self.counts.cumsum(dim=1) >= 0.95 * number[:, None]
        p95: Float64[Tensor, "4"] = (reached.int().argmax(dim=1) + 1).double() / BINS_PER_MM
        return {region: ErrorStats(float(self.totals[i] / number[i]), float(p95[i]), float(self.worst[i])) for i, region in enumerate(REGIONS)}


@dataclass(frozen=True, slots=True)
class FittedPose:
    """Parameters of consecutive rows and what the inversion left over."""

    rotations: Float32[ndarray, "b 77 3"]
    """``soma_body.ROTATION_ENCODING``."""
    root_translation: Float32[ndarray, "b 3"]
    """World position of the hips, metres."""
    errors_mm: Float32[Tensor, "b v"]
    """Vertex correspondence error on every low vertex."""


class SmplxToSoma:
    """SMPL-X bodies to SOMA-X, one identity per call: fit at low, posed again at XLO."""

    def __init__(self, model_file: Path, *, num_betas: int, device: str, assets: Path | None = None) -> None:
        """Build both layers.

        Args:
            model_file: The SMPL-X file the source poses its bodies with; SOMA-X's identity model reads the same shape space.
            num_betas: Shape coefficients of the source.
            device: ``cuda`` or ``cpu``.
            assets: SOMA-X model directory; None takes the pinned snapshot.
        """
        root: Path = soma_x_snapshot(list(SOMA_X_FILES)) if assets is None else assets
        self.device: torch.device = torch.device(device)
        self.low, self.xlo = (
            SOMALayer(
                data_root=root, device=device, lod=lod, identity_model_type="smplx",
                identity_model_kwargs={"model_path": str(model_file), "num_betas": num_betas},
                enable_procedural_transforms=False, correctives_model_path=None,
            ).requires_grad_(False)
            for lod in (FIT_LOD, LOD)
        )  # fmt: skip
        self.inversion: pose_inversion.PoseInversion = pose_inversion.PoseInversion(self.low, low_lod=True)
        with np.load(model_file, allow_pickle=False) as model:
            regions: Int64[ndarray, "10475"] = smplx_vertex_regions(model["weights"])
        self.source_regions: Int64[Tensor, "10475"] = torch.from_numpy(regions).to(self.device)
        self.low_regions: Int64[Tensor, "v"] = self._carried_regions()
        names: tuple[str, ...] = tuple(self.xlo.public_joint_names)
        self.parents: list[int] = self.xlo.output_joint_parent_ids.tolist()
        if names[0] != "Root" or names[1] != "Hips":
            raise ValueError(f"unexpected SOMA-X skeleton: it starts with {names[:2]}")
        faces: UInt32[ndarray, "f 3"] = self.xlo.faces.cpu().numpy().astype(np.uint32)
        links: tuple[tuple[int, int], ...] = tuple((self.parents[joint] - 1, joint - 1) for joint in range(2, len(names)))
        self.skeleton: SomaSkeleton = SomaSkeleton(faces=faces, joint_names=names[1:], links=links)
        self.pairs: Int64[ndarray, "p"] = np.array([names.index(name) for name in JOINT_PAIRS.values()], dtype=np.int64)

    def _carried_regions(self) -> Int64[Tensor, "v"]:
        """The region of the SMPL-X corner that weighs most in each low vertex; the inner face, which SMPL-X lacks, has none."""
        carry = self.low.identity_model._to_soma_interp
        corners: Int64[Tensor, "v 3"] = carry.F_src_torch[carry.face_ids]
        nearest: Int64[Tensor, "v"] = corners.gather(1, carry.bary_coords[:, :3].argmax(dim=1, keepdim=True))[:, 0]
        regions: Int64[Tensor, "v"] = self.source_regions[nearest].clone()
        regions[torch.as_tensor(self.low.excluded_vert_ids, device=self.device).long()] = -1
        return regions

    def prepare(self, betas: Float32[ndarray, "s"]) -> None:
        """Take one person's shape: the bind pose and rest mesh of both layers."""
        identity: Float32[Tensor, "1 s"] = torch.from_numpy(betas)[None].to(self.device)
        with torch.no_grad():
            self.inversion.prepare_identity(identity)
            self.xlo.prepare_identity(identity)

    def invert(self, vertices: Float32[Tensor, "b 10475 3"]) -> FittedPose:
        """The pose of each row of the prepared person, every row fitted on its own."""
        with cholesky_steps(), torch.no_grad():
            result = self.inversion.fit(vertices)
        matrices: Float64[ndarray, "k 3 3"] = result["rotations"][:, 1:].double().cpu().numpy().reshape(-1, 3, 3)
        return FittedPose(
            rotations=Rotation.from_matrix(matrices).as_rotvec().reshape(len(vertices), -1, 3).astype(np.float32),
            root_translation=result["root_translation"].cpu().numpy(),
            errors_mm=result["per_vertex_error"] * 1000,
        )

    def pose(self, layer: SOMALayer, rotations: Float32[ndarray, "b 77 3"], root_translation: Float32[ndarray, "b 3"]) -> SOMAPoseOutput:
        """Pose ``layer`` (``low`` or ``xlo``) from logged parameters (``soma_body.POSE_CALL``)."""
        with torch.no_grad():
            return layer.pose(
                torch.from_numpy(rotations).to(self.device), transl=torch.from_numpy(root_translation).to(self.device), absolute_pose=True, apply_correctives=False
            )

    def fit(self, betas: Float32[ndarray, "s"], batches: Iterable[PosedBatch]) -> SomaBodyFit:
        """Fit every row of one person.

        Args:
            betas: Float32[ndarray, "s"] SMPL-X shape of the person.
            batches: The posed source, consecutive rows; a batch is one inversion, so its size bounds the memory.
        """
        self.prepare(betas)
        counted: Tensor = self.low_regions >= 0
        vertex, surface = RegionErrors(self.low_regions), RegionErrors(self.source_regions)
        distance: SurfaceDistance = SurfaceDistance(self.xlo.faces)
        poses: list[FittedPose] = []
        medians: list[Float32[ndarray, "b"]] = []
        xlo: list[Float32[ndarray, "b v 3"]] = []
        joints: list[Float32[ndarray, "b 77 3"]] = []
        source_joints: list[Float32[ndarray, "b p 3"]] = []
        frames: list[Float32[ndarray, "b p 3 3"]] = []
        pair_parents: list[int] = [self.parents[joint] for joint in self.pairs]
        for batch in batches:
            source: Float32[Tensor, "b 10475 3"] = torch.from_numpy(batch.vertices).to(self.device)
            pose: FittedPose = self.invert(source)
            posed: SOMAPoseOutput = self.pose(self.xlo, pose.rotations, pose.root_translation)
            vertex.add(pose.errors_mm)
            surface.add(distance(source, posed.vertices) * 1000)
            medians.append(pose.errors_mm[:, counted].median(dim=1).values.cpu().numpy())
            poses.append(FittedPose(pose.rotations, pose.root_translation, pose.errors_mm[:0]))
            xlo.append(posed.vertices.cpu().numpy())
            joints.append(posed.joints.cpu().numpy())
            source_joints.append(batch.joints[:, list(JOINT_PAIRS)])
            frames.append(posed.transforms[:, pair_parents, :3, :3].cpu().numpy())
        fitted_joints: Float32[ndarray, "t 77 3"] = np.concatenate(joints)
        errors: tuple[Float32[ndarray, "t p"], Float32[ndarray, "t p"]] = joint_errors_mm(
            np.concatenate(source_joints), fitted_joints[:, self.pairs - 1], np.concatenate(frames)
        )
        raw, constant_removed = errors
        pair_region: Int64[ndarray, "p"] = np.asarray(SMPLX_JOINT_REGION, dtype=np.int64)[list(JOINT_PAIRS)]
        of_region: dict[Region, Float32[ndarray, "t k"]] = {region: constant_removed[:, pair_region == index] for index, region in enumerate(REGIONS)}
        return SomaBodyFit(
            identity=betas,
            rotations=np.concatenate([pose.rotations for pose in poses]),
            root_translation=np.concatenate([pose.root_translation for pose in poses]),
            vertices=np.concatenate(xlo),
            joints=fitted_joints,
            fit_error_mm=np.concatenate(medians),
            vertex_error_mm=np.concatenate(vertex.rows),
            xlo_surface_mm=np.concatenate(surface.rows),
            joint_error_mm=np.stack([values.mean(axis=1) for values in of_region.values()], axis=1),
            vertex_stats=vertex.stats(),
            xlo_surface_stats=surface.stats(),
            joint_stats={region: ErrorStats(float(values.mean()), float(np.percentile(values, 95)), float(values.max())) for region, values in of_region.items()},
            joint_raw_mm={region: float(raw[:, pair_region == index].mean()) for index, region in enumerate(REGIONS)},
        )
