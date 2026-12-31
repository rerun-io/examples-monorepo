"""A SOMA-X body fitted to a posed SMPL-X body: what a fit holds, how its errors are measured, and its Rerun layout.

Two kinds of error, never to be read as one another:

- **vertex correspondence error** (``vertex_error_mm``, ``fit_error_mm``): the distance between a vertex of the fitted SOMA-X
  mesh at the fitting level (low, 4,505 vertices) and the same surface point of the source mesh, the source carried to SOMA's
  topology. Sliding along the surface counts.
- **surface distance** (``xlo_surface_mm``): the distance from each source vertex to the nearest point of the logged XLO mesh
  (612 vertices). Sliding does not count; the coarseness of the drawn mesh does.

Both split into the ``REGIONS`` of ``smplx_vertex_regions``. Pure Rerun and numpy: the fit needs SOMA-X and lives in
``dataforge.soma_body_fit``.
"""

from dataclasses import dataclass, fields
from typing import Literal, TypeAlias

import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float32, Float64, Int64, UInt32
from numpy import ndarray

from dataforge import meshes
from dataforge.logging_toolkit import frame_index_column, time_column
from dataforge.soma_x import SOMA_X_REPO_ID, SOMA_X_REVISION, fixed_rows, log_skeleton_static

Region: TypeAlias = Literal["body", "hands", "head", "legs"]
REGIONS: tuple[Region, ...] = ("body", "hands", "head", "legs")
"""Order of every per-region column."""
REGION_RULE: str = (
    "SMPL-X part of the joint with the largest skinning weight: hands = wrists and fingers, head = head and jaw (no neck), "
    "legs = hips to feet, body = the rest (torso, neck, shoulders, arms to the wrist). SOMA-X vertices take the part of the "
    "SMPL-X surface point they are carried from. The eyeballs, inside the head, are left out"
)
EYEBALL: int = -1
"""Region index of the eyeball vertices, which no error counts."""
SMPLX_JOINT_REGION: tuple[int, ...] = tuple(
    EYEBALL if joint in (23, 24)
    else 1 if joint in (20, 21) or joint >= 25
    else 2 if joint in (15, 22)
    else 3 if joint in (1, 2, 4, 5, 7, 8, 10, 11)
    else 0
    for joint in range(55)
)
"""Index into ``REGIONS`` of each of SMPL-X's 55 joints."""


def _joint_pairs() -> dict[int, str]:
    pairs: dict[int, str] = {
        0: "Hips", 1: "LeftLeg", 2: "RightLeg", 4: "LeftShin", 5: "RightShin", 7: "LeftFoot", 8: "RightFoot", 12: "Neck1", 15: "Head",
        16: "LeftArm", 17: "RightArm", 18: "LeftForeArm", 19: "RightForeArm", 20: "LeftHand", 21: "RightHand",
    }  # fmt: skip
    for side, first in (("Left", 25), ("Right", 40)):
        for finger, name in enumerate(("Index", "Middle", "Pinky", "Ring", "Thumb")):
            for bone in range(3):  # SOMA-X counts a finger's metacarpal as bone 1, the thumb has none
                pairs[first + 3 * finger + bone] = f"{side}Hand{name}{bone + (1 if name == 'Thumb' else 2)}"
    return pairs


JOINT_PAIRS: dict[int, str] = _joint_pairs()
"""SMPL-X joint index to the SOMA-X joint at the same articulation. Spine, collar and toe joints have no counterpart."""
JOINT_ERROR_METHOD: str = (
    "distance between the SMPL-X joint and the paired SOMA-X joint after a constant offset per bone is removed: the two rigs place "
    "a joint differently in the same body, so the offset (median over the sequence, in the frame of the SOMA-X parent joint) is no "
    "error. The raw distance is the property joint_raw_mm"
)
FIT_METHOD: str = (
    "SOMA-X PoseInversion (body_iters 2, full_iters 1, lie_iters 3) on the SMPL-X mesh carried to SOMA-X's low topology, each row on "
    "its own (no smoothing); no pose correctives, no procedural twist joints"
)
POSE_CALL: str = "SOMALayer(identity_model_type, enable_procedural_transforms=False).pose(rotations, transl=root_translation, absolute_pose=True, apply_correctives=False)"
ROTATION_ENCODING: str = "axis-angle, absolute local rotation of each of SOMA-X's 77 public joints without Root (absolute_pose=True), one row per joint"
MESH_ALBEDO: tuple[float, float, float, float] = (0.8, 0.4, 0.2, 0.6)
"""Orange, against the grey-blue of the source's own body mesh (``hands.BODY_ALBEDO``)."""
JOINT_RADIUS_M: float = 0.006
MESH_ROWS: int = 256
"""Mesh rows per chunk: ~1.9 MB of XLO vertices."""


def smplx_vertex_regions(skinning_weights: Float32[ndarray, "v 55"] | Float64[ndarray, "v 55"]) -> Int64[ndarray, "v"]:
    """Index into ``REGIONS`` of each SMPL-X vertex, ``EYEBALL`` for the eyeballs (``REGION_RULE``)."""
    return np.asarray(SMPLX_JOINT_REGION, dtype=np.int64)[skinning_weights.argmax(axis=1)]


@dataclass(frozen=True, slots=True)
class ErrorStats:
    """One error over every vertex (or joint) of a region and every row."""

    mean: float
    p95: float
    max: float


@dataclass(frozen=True, slots=True)
class SomaSkeleton:
    """The logged mesh's triangles and the joint tree; fixed for the model."""

    faces: UInt32[ndarray, "f 3"]
    """XLO triangles."""
    joint_names: tuple[str, ...]
    """The 77 public joints, without Root."""
    links: tuple[tuple[int, int], ...]
    """(parent, child) of every joint but the hips."""


@dataclass(frozen=True, slots=True)
class SomaBodyFit:
    """One person's SOMA-X fit over the rows of a sequence. Lengths in metres, errors in millimetres."""

    identity: Float32[ndarray, "c"]
    """SOMA-X identity: the source's SMPL-X betas in SOMA-X's ``smplx`` identity model."""
    rotations: Float32[ndarray, "t 77 3"]
    """``ROTATION_ENCODING``."""
    root_translation: Float32[ndarray, "t 3"]
    """World position of the hips (SOMALayer's ``transl``)."""
    vertices: Float32[ndarray, "t v 3"]
    """XLO vertices posed from ``rotations`` and ``root_translation``."""
    joints: Float32[ndarray, "t 77 3"]
    """SOMA-X joints."""
    fit_error_mm: Float32[ndarray, "t"]
    """Median vertex correspondence error of the row, every region together."""
    vertex_error_mm: Float32[ndarray, "t 4"]
    """Mean vertex correspondence error per region."""
    xlo_surface_mm: Float32[ndarray, "t 4"]
    """Mean distance of the source vertices to the logged XLO surface, per region."""
    joint_error_mm: Float32[ndarray, "t 4"]
    """Mean joint error per region (``JOINT_ERROR_METHOD``)."""
    vertex_stats: dict[Region, ErrorStats]
    """Vertex correspondence error over every vertex and row."""
    xlo_surface_stats: dict[Region, ErrorStats]
    """Distance to the XLO surface over every source vertex and row."""
    joint_stats: dict[Region, ErrorStats]
    """Joint error over every paired joint and row."""
    joint_raw_mm: dict[Region, float]
    """Mean joint distance before the constant offset is removed: mostly the rigs' difference."""

    def __post_init__(self) -> None:
        rows: dict[str, ndarray] = {item.name: value for item in fields(self) if isinstance(value := getattr(self, item.name), ndarray) and item.name != "identity"}
        lengths: dict[str, int] = {name: len(values) for name, values in rows.items()}
        if len(set(lengths.values())) != 1 or not lengths["rotations"]:
            raise ValueError(f"per-row arrays disagree on the row count: {lengths}")
        broken: list[str] = [name for name, values in {"identity": self.identity, **rows}.items() if not np.isfinite(values).all()]
        if broken:
            raise ValueError(f"non-finite values in {', '.join(broken)}")


def joint_errors_mm(
    source: Float32[ndarray, "t p 3"], fitted: Float32[ndarray, "t p 3"], frames: Float32[ndarray, "t p 3 3"]
) -> tuple[Float32[ndarray, "t p"], Float32[ndarray, "t p"]]:
    """Distance of paired joints, raw and with each pair's constant offset removed (``JOINT_ERROR_METHOD``).

    Args:
        source: Float32[ndarray, "t p 3"] source joints, world metres.
        fitted: Float32[ndarray, "t p 3"] the paired SOMA-X joints.
        frames: Float32[ndarray, "t p 3 3"] world rotation of each SOMA-X joint's parent: the frame the offset is constant in.
    """
    offset: Float32[ndarray, "t p 3"] = source - fitted
    local: Float32[ndarray, "t p 3"] = np.einsum("tpji,tpj->tpi", frames, offset)
    left: Float32[ndarray, "t p 3"] = local - np.median(local, axis=0)
    return np.linalg.norm(offset, axis=-1) * 1000, np.linalg.norm(left, axis=-1) * 1000


def _stat_fields(name: str, stats: dict[Region, ErrorStats]) -> dict[str, float]:
    return {f"{region}_{name}_{field}": getattr(stats[region], field) for region in REGIONS for field in ("mean", "p95", "max")}


def fit_properties(fit: SomaBodyFit, skeleton: SomaSkeleton, *, lod: str, fit_lod: str) -> rr.AnyValues:
    """``property:soma:*``: the model and its levels, then the errors of the whole sequence, each kind under its own name."""
    error: Float32[ndarray, "t"] = fit.fit_error_mm
    values: dict[str, float | int | str] = {
        "model": "SOMA-X",
        "lod": lod,
        "fit_lod": fit_lod,
        "num_vertices": fit.vertices.shape[1],
        "num_faces": len(skeleton.faces),
        "fitted_rows": len(error),
        "assets_repo": SOMA_X_REPO_ID,
        "assets_revision": SOMA_X_REVISION,
        "method": FIT_METHOD,
        "regions": REGION_RULE,
        "vertex_error": f"vertex correspondence at the {fit_lod} level: fitted vertex to the same surface point of the source",
        "xlo_surface": f"surface distance: source vertex to the nearest point of the logged {lod} mesh, no correspondence",
        "joint_error": JOINT_ERROR_METHOD,
        "fit_error_mm_median": float(np.median(error)),
        "fit_error_mm_p95": float(np.percentile(error, 95)),
        "fit_error_mm_max": float(error.max()),
        **_stat_fields("vertex_error_mm", fit.vertex_stats),
        **_stat_fields("xlo_surface_mm", fit.xlo_surface_stats),
        **_stat_fields("joint_error_mm", fit.joint_stats),
        **{f"{region}_joint_raw_mm_mean": fit.joint_raw_mm[region] for region in REGIONS},
    }
    return rr.AnyValues(**values)  # pyrefly: ignore[bad-argument-type]  # an unpacked dict could, to pyrefly, fill drop_untyped_nones


def log_soma_body(
    recording: rr.RecordingStream,
    path: str,
    *,
    fit: SomaBodyFit,
    skeleton: SomaSkeleton,
    times_ns: Int64[ndarray, "t"],
    frame_indices: Int64[ndarray, "t"],
    lod: str,
    fit_lod: str,
) -> None:
    """``<path>/{mesh,joints,params}`` at every row, and the errors of the sequence as ``property:soma:*``."""
    count: int = len(fit.vertices)
    if not len(times_ns) == len(frame_indices) == count:
        raise ValueError(f"{len(times_ns)} times and {len(frame_indices)} frame indices for {count} fitted rows")
    mesh, joints, params = f"{path}/mesh", f"{path}/joints", f"{path}/params"
    meshes.log_mesh_topology(recording, mesh, topology=skeleton.faces, albedo_factor=MESH_ALBEDO)
    log_skeleton_static(
        recording, path, joints, label="SOMA-X joints", joint_names=skeleton.joint_names, links=skeleton.links, radius_m=JOINT_RADIUS_M
    )
    for rows in (slice(start, start + MESH_ROWS) for start in range(0, count, MESH_ROWS)):
        vertices: Float32[ndarray, "b v 3"] = fit.vertices[rows]
        meshes.log_mesh_frames(
            recording, mesh, times_ns=times_ns[rows], frame_indices=frame_indices[rows], vertices=vertices, trusted=[True] * len(vertices)
        )
    indexes: list[rr.TimeColumn] = [time_column(times_ns), frame_index_column(frame_indices)]
    points: rr.ComponentColumnList = rr.Points3D.columns(positions=fit.joints.reshape(-1, 3)).partition([fit.joints.shape[1]] * count)
    rr.send_columns(joints, indexes=indexes, columns=points, recording=recording)
    rr.log(
        params,
        rr.AnyValues(
            identity_model_type="smplx",
            identity=fixed_rows(fit.identity[None]),
            lod=lod,
            fit_lod=fit_lod,
            assets_repo=SOMA_X_REPO_ID,
            assets_revision=SOMA_X_REVISION,
            rotation_encoding=ROTATION_ENCODING,
            pose_call=POSE_CALL,
            joint_names=pa.array(skeleton.joint_names),
            regions=REGION_RULE,
        ),
        static=True,
        recording=recording,
    )
    per_region: dict[str, Float32[ndarray, "t 4"]] = {
        "vertex_error_mm": fit.vertex_error_mm,
        "xlo_surface_mm": fit.xlo_surface_mm,
        "joint_error_mm": fit.joint_error_mm,
    }
    rr.send_columns(
        params,
        indexes=indexes,
        columns=rr.AnyValues.columns(
            rotations=fixed_rows(fit.rotations.reshape(count, -1)),
            root_translation=fixed_rows(fit.root_translation),
            fit_error_mm=pa.array(fit.fit_error_mm, type=pa.float32()),
            **{f"{region}_{name}": pa.array(errors[:, index], type=pa.float32()) for name, errors in per_region.items() for index, region in enumerate(REGIONS)},
        ),
        recording=recording,
    )
    recording.send_property("soma", fit_properties(fit, skeleton, lod=lod, fit_lod=fit_lod))
