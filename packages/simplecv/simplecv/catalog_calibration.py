"""Read a camera's static calibration back out of a Rerun catalog layer.

The inverse of ``simplecv.rerun_log_utils.log_pinhole``: the camera node carries a
static ``Transform3D`` (``cam_R_world`` / ``cam_t_world``, logged ``from_parent``)
and its ``pinhole`` child a static ``Pinhole`` (``image_from_camera`` plus the
``resolution``). Rerun stores both 3x3 matrices column-major, so they are
transposed here — the one place that convention lives on the read side. A camera
logged with distortion (``PinholeWithDistortion``) also carries the simplecv
``DistortionModel`` / ``DistortionCoefficients`` components on its ``pinhole`` child;
``read_camera_models`` returns them alongside the pinhole. ``camera_models_from_static_table`` decodes the static
columns whatever they come from: the catalog (``read_camera_models``) or a recording file
(``read_camera_models_from_store``). ``read_lens`` reads MAMMA's Vicon radial lens, which dataforge logs as AnyValues
cells on the camera node rather than as ``DistortionModel`` components.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import rerun.chunk as rrc
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry, DatasetSelection

from simplecv.camera_parameters import MEI_CATALOG_MODELS, Extrinsics, Intrinsics, MeiParameters, PinholeParameters
from simplecv.rerun_custom_types import _DISTORTION_COEFF_COMPONENT as DISTORTION_COEFFICIENTS_COMPONENT
from simplecv.rerun_custom_types import _DISTORTION_MODEL_COMPONENT as DISTORTION_MODEL_COMPONENT
from simplecv.rrd_query_utils import first_valid_value, flatten_floats
from simplecv.sensors.camera.vicon_radial import VICON_RADIAL_MODEL, ViconRadialLens


@dataclass(frozen=True, slots=True)
class CatalogDistortion:
    """A camera's lens distortion as ``PinholeWithDistortion`` logged it."""

    model: str
    """The ``DistortionModel`` name, lower case, e.g. ``brown_conrady`` or ``kannala_brandt``."""
    coefficients: Float64[ndarray, " n"]
    """The ``DistortionCoefficients`` in that model's logged order (``rerun_custom_types.PinholeWithDistortion``)."""


@dataclass(frozen=True, slots=True)
class CatalogCameraCalibration:
    """One camera node's static calibration: the pinhole and, when logged, its distortion."""

    pinhole: PinholeParameters
    """Intrinsics (``Pinhole``) and ``cam_T_world`` (the node's ``Transform3D``)."""
    distortion: CatalogDistortion | None
    """None when the camera carries no distortion components."""
    mei: MeiParameters | None = None
    """The typed unified-sphere model when the distortion names one (``MEI_CATALOG_MODELS``), either name: read the
    model's focal here, not off ``pinhole``, which a unified-name camera states as the viewer's paraxial pinhole."""
    node_name: str | None = None
    """The camera node's static ``name`` component when logged."""


@dataclass(frozen=True, slots=True)
class RigPoses:
    """Temporal ``world_T_rig`` poses read from a rig node's ``Transform3D``."""

    t_ns: Int64[ndarray, " p"]
    """Timestamps in nanoseconds."""
    translation: Float64[ndarray, "p 3"]
    """Rig positions in world coordinates (metres)."""
    quaternion_xyzw: Float64[ndarray, "p 4"]
    """Unit XYZW orientations (Rerun wire order)."""

    def world_from_rig(self) -> Float64[ndarray, "p 4 4"]:
        """Return ``(p, 4, 4)`` homogeneous ``world_T_rig`` matrices."""
        count: int = len(self.t_ns)
        if count == 0:
            return np.empty((0, 4, 4), dtype=np.float64)
        poses: Float64[ndarray, "p 4 4"] = np.tile(np.eye(4, dtype=np.float64), (count, 1, 1))
        poses[:, :3, :3] = _quat_xyzw_to_matrix(self.quaternion_xyzw / np.linalg.norm(self.quaternion_xyzw, axis=1, keepdims=True))
        poses[:, :3, 3] = self.translation
        return poses


def _quat_xyzw_to_matrix(q: Float64[ndarray, "... 4"]) -> Float64[ndarray, "... 3 3"]:
    """Convert unit XYZW quaternion(s) to 3x3 rotation matrix/matrices."""
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    rows: list[Float64[ndarray, "... 3"]] = [
        np.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], axis=-1),
        np.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], axis=-1),
        np.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=-1),
    ]
    return np.stack(rows, axis=-2)


def read_static_transform(
    table: pa.Table, entity: str, *, default_relation: int = 1
) -> tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]] | None:
    """Decode an entity's static ``Transform3D`` into ``(child_R_parent, child_t_parent)``, or None if absent."""

    def opt(field: str) -> Float64[ndarray, " n"] | None:
        column: str = f"{entity}:Transform3D:{field}"
        if column not in table.column_names:
            return None
        val: object = first_valid_value(table.column(column), allow_none=True, component_name=column)
        return None if val is None else np.asarray(val, dtype=np.float64).reshape(-1)

    mat3x3, quat, trans = opt("mat3x3"), opt("quaternion"), opt("translation")
    if mat3x3 is None and quat is None and trans is None:
        return None
    if mat3x3 is not None:
        rot: Float64[ndarray, "3 3"] = mat3x3.reshape(3, 3).T
    elif quat is not None:
        norm: float = float(np.linalg.norm(quat))
        if quat.size != 4 or not np.isfinite(norm) or abs(norm - 1.0) >= 1e-6:
            raise ValueError(f"{entity}: quaternion {quat.tolist()} is not a unit rotation")
        rot = _quat_xyzw_to_matrix(quat)
    else:
        rot = np.eye(3, dtype=np.float64)
    vec: Float64[ndarray, "3"] = trans.reshape(3) if trans is not None else np.zeros(3, dtype=np.float64)
    rel_arr: Float64[ndarray, " n"] | None = opt("relation")
    relation: int = int(rel_arr[0]) if rel_arr is not None else default_relation
    if relation == 2:
        return rot, vec
    if relation == 1:
        return rot.T, -(rot.T @ vec)
    raise ValueError(f"{entity}: unknown Transform3D relation {relation}")


def rig_poses_from_table(
    table: pa.Table, rig_entity: str = "/world/rig_00", timeline: str = "video_time", *, where: str = "", strict_alignment: bool = False
) -> RigPoses:
    """Decode temporal ``Transform3D`` rig poses from an Arrow table."""
    entity: str = rig_entity if rig_entity.startswith("/") else f"/{rig_entity}"
    t_col, q_col = f"{entity}:Transform3D:translation", f"{entity}:Transform3D:quaternion"
    empty: RigPoses = RigPoses(np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float64), np.empty((0, 4), dtype=np.float64))
    if t_col not in table.column_names or q_col not in table.column_names or table.num_rows == 0:
        return empty
    row_t_ns: Int64[ndarray, " r"] = np.asarray(table[timeline].combine_chunks().cast(pa.int64()))
    t_arr, q_arr = table[t_col].combine_chunks(), table[q_col].combine_chunks()
    t_valid: Bool[ndarray, " r"] = t_arr.is_valid().to_numpy(zero_copy_only=False)
    q_valid: Bool[ndarray, " r"] = q_arr.is_valid().to_numpy(zero_copy_only=False)
    if strict_alignment:
        if not np.array_equal(t_valid, q_valid):
            bad: Int64[ndarray, " d"] = np.flatnonzero(t_valid != q_valid)
            prefix: str = f"{where}: " if where else ""
            raise ValueError(
                f"{prefix}{bad.size} of {row_t_ns.size} rig rows carry a translation without a quaternion or a quaternion without a translation, "
                f"the first at {int(row_t_ns[bad[0]])} ns; a pose needs both, and reading each component off its own rows would give it another row's rotation"
            )
        pos: Float64[ndarray, "p 3"] = flatten_floats(t_arr).reshape(-1, 3)
        return empty if pos.shape[0] == 0 else RigPoses(row_t_ns[t_valid], pos, flatten_floats(q_arr).reshape(-1, 4))
    both: Bool[ndarray, " r"] = t_valid & q_valid
    if not bool(both.any()):
        return empty
    indices: pa.Array = pa.array(np.flatnonzero(both))
    pos, quat, t_ns = flatten_floats(t_arr.take(indices)).reshape(-1, 3), flatten_floats(q_arr.take(indices)).reshape(-1, 4), row_t_ns[both]
    keep: Int64[ndarray, " p"] = np.flatnonzero(np.isfinite(pos).all(axis=1) & np.isfinite(quat).all(axis=1) & (np.linalg.norm(quat, axis=1) > 0))
    order: Int64[ndarray, " p"] = keep[np.argsort(t_ns[keep], kind="stable")]
    return RigPoses(t_ns[order], pos[order], quat[order])


def read_rig_poses(
    view: DatasetSelection, rig_entity: str = "/world/rig_00", timeline: str = "video_time", *, where: str = "", strict_alignment: bool = False
) -> RigPoses:
    """Query a catalog segment view for temporal ``world_T_rig`` poses."""
    entity: str = rig_entity if rig_entity.startswith("/") else f"/{rig_entity}"
    table: pa.Table = (
        view.filter_contents([entity])
        .reader(index=timeline)
        .select(timeline, f"{entity}:Transform3D:translation", f"{entity}:Transform3D:quaternion")
        .to_arrow_table()
    )
    return rig_poses_from_table(table, entity, timeline, where=where, strict_alignment=strict_alignment)


def read_camera_calibration(dataset: DatasetEntry, segment_id: str, camera_entities: Sequence[str]) -> dict[str, PinholeParameters]:
    """Read the static pinhole calibration of the given camera nodes.

    Needs only the four calibration components: a camera's distortion components, complete or not, are not read.

    Args:
        dataset: Catalog dataset entry.
        segment_id: Segment to read.
        camera_entities: Camera node entity paths, e.g. ``/world/rig_00/cam_00``.

    Returns:
        Float64 pinhole parameters (RDF, ``cam_T_world``) keyed by camera entity path.

    Raises:
        ValueError: If a camera lacks one of the four calibration components in this segment.
    """
    return {entity: model.pinhole for entity, model in _read_cameras(dataset, segment_id, camera_entities, with_distortion=False).items()}


def read_camera_models(dataset: DatasetEntry, segment_id: str, camera_entities: Sequence[str]) -> dict[str, CatalogCameraCalibration]:
    """Read the static pinhole calibration and the distortion of the given camera nodes, in one query.

    Args:
        dataset: Catalog dataset entry.
        segment_id: Segment to read.
        camera_entities: Camera node entity paths, e.g. ``/world/rig_00/cam_00``; each carries the
            ``Transform3D`` and has a ``pinhole`` child carrying the ``Pinhole``.

    Returns:
        The calibration keyed by camera entity path.

    Raises:
        ValueError: If a camera lacks one of the four calibration components in this segment, or carries a
            distortion model without coefficients.
    """
    return _read_cameras(dataset, segment_id, camera_entities, with_distortion=True)


def read_camera_models_from_store(store: rrc.LazyStore, camera_entities: Sequence[str], where: str) -> dict[str, CatalogCameraCalibration]:
    """``read_camera_models`` for a recording file: the same static columns, read from its store.

    Raises:
        ValueError: As ``read_camera_models``, naming ``where`` (e.g. the file).
    """
    chunks: list[rrc.Chunk] = store.stream().filter(content=[f"{entity}/**" for entity in camera_entities], is_static=True).to_chunks()
    table: pa.Table = rrc.ChunkStore.from_chunks(chunks).reader(index=None).to_arrow_table()
    return camera_models_from_static_table(table, camera_entities, where)


def _read_cameras(
    dataset: DatasetEntry, segment_id: str, camera_entities: Sequence[str], *, with_distortion: bool
) -> dict[str, CatalogCameraCalibration]:
    """One query for the camera nodes; the pinhole always, the distortion components only when asked for."""
    view = dataset.filter_segments(segment_id).filter_contents([f"{entity}/**" for entity in camera_entities])
    return camera_models_from_static_table(
        view.reader(index=None).to_arrow_table(), camera_entities, f"segment {segment_id}", with_distortion=with_distortion
    )


def camera_models_from_static_table(
    table: pa.Table, camera_entities: Sequence[str], where: str, *, with_distortion: bool = True
) -> dict[str, CatalogCameraCalibration]:
    """Decode the camera nodes' calibration from a static table (``reader(index=None)`` of a catalog view or a store).

    Raises:
        ValueError: If a camera lacks one of the four calibration components, naming ``where``.
    """

    def static_value(column_name: str) -> Float64[ndarray, " n"]:
        if column_name not in table.column_names:
            raise ValueError(f"column {column_name} has no data in {where}")
        return np.asarray(first_valid_value(table.column(column_name), component_name=column_name), dtype=np.float64).reshape(-1)

    calibration: dict[str, CatalogCameraCalibration] = {}
    for entity in camera_entities:
        transform: tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]] | None = read_static_transform(table, entity, default_relation=2)
        if transform is None:
            raise ValueError(f"column {entity}:Transform3D:mat3x3 has no data in {where}")
        cam_R_world: Float64[ndarray, "3 3"] = transform[0]
        cam_t_world: Float64[ndarray, "3"] = transform[1]
        image_from_camera: Float64[ndarray, "3 3"] = static_value(f"{entity}/pinhole:Pinhole:image_from_camera").reshape(3, 3).T
        resolution_wh: Float64[ndarray, "2"] = static_value(f"{entity}/pinhole:Pinhole:resolution").reshape(2)
        pinhole: PinholeParameters = PinholeParameters(
            name=entity.removeprefix("/world/").replace("/", "_"),
            intrinsics=Intrinsics(camera_conventions="RDF", k_matrix=image_from_camera, width=int(resolution_wh[0]), height=int(resolution_wh[1])),
            extrinsics=Extrinsics(cam_R_world=cam_R_world, cam_t_world=cam_t_world),
        )
        name_column: str = f"{entity}:name"
        node_name: str | None = None
        if name_column in table.column_names:
            raw_name: object = first_valid_value(table.column(name_column), allow_none=True, component_name=name_column)
            if isinstance(raw_name, list):
                raw_name = raw_name[0] if raw_name else None
            if raw_name is not None:
                node_name = str(raw_name)
        model_column: str = f"{entity}/pinhole:{DISTORTION_MODEL_COMPONENT}"
        distortion: CatalogDistortion | None = None
        if with_distortion and model_column in table.column_names:
            model: object = first_valid_value(table.column(model_column), allow_none=True, component_name=model_column)
            # The model is a one-element string batch; unwrap it the way the coefficients are flattened.
            if isinstance(model, list):
                model = model[0] if model else None
            if model is not None:
                distortion = CatalogDistortion(
                    model=str(model).lower(), coefficients=static_value(f"{entity}/pinhole:{DISTORTION_COEFFICIENTS_COMPONENT}")
                )
        mei: MeiParameters | None = None
        if distortion is not None and distortion.model in MEI_CATALOG_MODELS:
            mei = MeiParameters.from_catalog(
                distortion.model, distortion.coefficients, image_from_camera, int(resolution_wh[0]), int(resolution_wh[1]), name=pinhole.name
            )
        calibration[entity] = CatalogCameraCalibration(pinhole=pinhole, distortion=distortion, mei=mei, node_name=node_name)
    return calibration


def read_lens(table: pa.Table, entity: str) -> ViconRadialLens | None:
    """The Vicon radial lens of camera node ``entity`` in a static table, from its AnyValues cells.

    The cells are ``camera_model`` (``vicon_radial_2``), ``vicon_radial_2`` (``[cx, cy, k1, k2, k3]``) and the native grid
    ``source_width`` / ``source_height`` (``simplecv.sensors.camera.vicon_radial``).

    Returns:
        The lens, or None when the node states no ``camera_model`` or ``pinhole``.

    Raises:
        ValueError: The node names another model, or its lens cells are missing or malformed.
    """

    def cell(name: str) -> object | None:
        column_name: str = f"{entity}:{name}"
        if column_name not in table.column_names:
            return None
        return first_valid_value(table.column(column_name), allow_none=True, component_name=column_name)

    model: object | None = cell("camera_model")
    if isinstance(model, list):
        model = model[0] if model else None
    if model is None or model == "pinhole":
        return None
    if model != VICON_RADIAL_MODEL:
        raise ValueError(f"{entity}: camera_model {model!r} is not a lens read here ({VICON_RADIAL_MODEL} and pinhole only)")
    values: object | None = cell(VICON_RADIAL_MODEL)
    width: object | None = cell("source_width")
    height: object | None = cell("source_height")
    coefficients: Float64[ndarray, " n"] = np.asarray([] if values is None else values, dtype=np.float64).reshape(-1)
    if len(coefficients) != 5 or width is None or height is None:
        raise ValueError(f"{entity}: {VICON_RADIAL_MODEL} needs [cx, cy, k1, k2, k3] and source_width/source_height")
    return ViconRadialLens(
        centre=coefficients[:2],
        radial=coefficients[2:],
        native_wh=(int(np.asarray(width).reshape(-1)[0]), int(np.asarray(height).reshape(-1)[0])),
    )
