"""Hand labels through the Rerun dataloader: the label columns are ``Field``s beside the video, fetched with it for each curated frame.

The 2D-keypoint datasets (GSI RoboCap-10k, Gen-HumanEgo) label every frame from columns on ``frame_index``: per camera the projected
COCO-133 keypoints, per hand the trust scalars, and for KeyNet (and mesh labels) the world keypoints and the rig pose. Declared as
``Field``s on the same curation as the video, they arrive in the same fetch block as the frames: no per-segment label queries.

KeyNet's keypoint input needs the pose 1, 2 and 20 tracker steps before the frame: those columns carry the window
``KEYNET_WINDOW``. A window offset without a row (before the segment's first frame) makes the dataloader skip the whole sample, so
KeyNet curations keep their frames ``WINDOW_REACH`` frames inside each segment (``rerun_source.sampled_curation``).

Each segment's camera calibration is static: one query per dataset reads every segment's (``segment_statics``). The subject's hand
size phi comes from the ``hand_stats`` layer (``apis.hand_stats_layer``), a property in the segment table.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from jaxtyping import Bool, Float32, Int64
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.experimental.dataloader import ColumnDecoder, DecodeRequest, Field, FieldBatch
from torch import Tensor

from handtrack.data.catalog import column_major_3x3, list_rows, rotation_from_quaternion_xyzw
from handtrack.data.segment_labels import STALE_TRACKER_STEPS

HANDS: str = "/world/gt/hands"
COCO_XYZ: str = "/world/gt/coco133_xyz"
RIG: str = "/world/rig_00"
MESH_ENTITIES: tuple[str, str] = (f"{HANDS}/left/mesh", f"{HANDS}/right/mesh")
KEYNET_WINDOW: tuple[int, ...] = (-STALE_TRACKER_STEPS, -2, -1, 0)
"""Offsets (frames) of the KeyNet label columns: the stale prior, the two extrapolation rows, the frame itself."""
WINDOW_REACH: int = STALE_TRACKER_STEPS
"""Frames before a KeyNet frame its window reads. TODO(rerun#upstream): a window offset without a row skips the whole sample in
rerun 0.44; once it can come back empty, the reach (and the frames it keeps out of KeyNet curations) can go."""
PHI_COLUMN: str = "property:hand_stats:phi"
"""The segment table column of the ``hand_stats`` layer's phi."""


def _scalar(column: pa.ChunkedArray) -> Float32[ndarray, "f"]:
    """First value of a list-of-number column per row; NaN where null or empty."""
    return np.asarray([v[0] if v else np.nan for v in column.to_pylist()], dtype=np.float32)


def dense_rows(column: pa.ChunkedArray, length: int, inner: int = 1) -> tuple[Float32[ndarray, "f ..."], Bool[ndarray, "f"]]:
    """Rows of a list column (``list<float>`` or ``list<fixed_size_list<float, inner>>``) holding exactly ``length`` items, as one
    float32 array of shape (rows, length[, inner]) with NaN in every other row, and the mask of those rows. Vectorised: no Python
    loop over rows (the producers share the training process's interpreter lock)."""
    lists: pa.ListArray = column.combine_chunks() if column.num_chunks != 1 else column.chunk(0)
    lengths: ndarray = lists.value_lengths().fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
    flat: pa.Array = lists.flatten()  # honours slicing and skips null rows
    if inner > 1:
        flat = flat.flatten()
    values: Float32[ndarray, "v"] = flat.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
    ok: Bool[ndarray, "f"] = lengths == length
    starts: Int64[ndarray, "f"] = np.concatenate(([0], np.cumsum(lengths * inner)[:-1]))
    shape: tuple[int, ...] = (len(lengths), length, inner) if inner > 1 else (len(lengths), length)
    out: Float32[ndarray, "f ..."] = np.full(shape, np.nan, dtype=np.float32)
    out[ok] = values[starts[ok][:, None] + np.arange(length * inner)].reshape(-1, *shape[1:])
    return out, ok


class RowValues(ColumnDecoder[Tensor]):
    """Each request's output rows as flat float32 arrays (one per window offset); a null or empty row is an empty array, never a
    skipped sample (a mesh ``Clear``, a frame without keypoints). Vectorised over the block: one flatten per field and block."""

    # pyrefly: ignore  # bad-override — the base decodes to Tensor; the dataloader only moves the value into the sample dict.
    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> list[tuple[ndarray, ...] | None]:
        column: pa.ListArray = batch.column
        values: pa.Array = column.values
        width: int = 1
        while pa.types.is_fixed_size_list(values.type) or pa.types.is_list(values.type):
            if pa.types.is_fixed_size_list(values.type):
                width *= values.type.list_size
                values = values.flatten()
            else:  # list<list<...>> (e.g. Mesh3D positions stored as nested lists) is not a label column we read
                raise TypeError(f"unsupported label column type {column.type}")
        flat: Float32[ndarray, "v"] = values.to_numpy(zero_copy_only=False).astype(np.float32, copy=False)
        offsets: Int64[ndarray, "r1"] = column.offsets.to_numpy(zero_copy_only=False).astype(np.int64) * width
        valid: Bool[ndarray, "r"] = np.asarray(column.is_valid())
        starts: Int64[ndarray, "r"] = offsets[:-1]  # offsets index the whole child array, also for a sliced column
        stops: Int64[ndarray, "r"] = np.where(valid, offsets[1:], starts)
        return [tuple(flat[starts[row] : stops[row]] for row in request.output_row_indices) for request in requests]

    @property
    def fill_latest_at(self) -> bool:
        """Exact rows only: a missing row must not be filled with an older frame's labels."""
        return False


@dataclass(frozen=True, slots=True)
class LabelColumns:
    """The label columns of one dataset (``None``: not read)."""

    uv: tuple[str, ...]
    uv_weight: tuple[str, ...]
    confidence: tuple[str, str]
    score: tuple[str, str] | None
    xyz: str | None
    xyz_weight: str | None
    rig_translation: str | None
    rig_rotation: str | None
    """``Transform3D:quaternion`` (xyzw) or ``Transform3D:mat3x3`` (column-major), whichever the dataset logs."""
    meshes: tuple[str, str] | None

    def all(self) -> list[str]:
        """Every column, the keypoints of each camera first."""
        return list(dict.fromkeys([*self.uv, *self.uv_weight, *self.keynet_windowed()]))

    def world(self) -> tuple[str, str]:
        """The world keypoint and keypoint-confidence columns (KeyNet and mesh labels read them)."""
        if self.xyz is None or self.xyz_weight is None:
            raise ValueError("these label columns hold no world keypoints")
        return self.xyz, self.xyz_weight

    def keynet_windowed(self) -> tuple[str, ...]:
        """The columns KeyNet reads on its whole window: trust, world and meshes (a prior row's mesh trust applies when that frame is
        a curated frame itself, ``keynet_rerun.coco3d_row_truth``); the rest only at the frame."""
        return tuple(c for c in (*self.confidence, *(self.score or ()), self.xyz, self.xyz_weight, self.rig_translation, self.rig_rotation, *(self.meshes or ()))
                     if c)


def label_columns(dataset: DatasetEntry, cameras: Sequence[str], labels: str, min_score: float | None, keynet: bool) -> LabelColumns:
    """The columns a dataset's labels need (``rerun_source.SourceSpec``'s ``cameras``, ``labels`` kind and ``min_score``); the rig rotation
    component comes from the dataset schema (one call per dataset)."""
    meshed: bool = labels == "coco133_mesh"
    world: bool = keynet or meshed
    rotation: str | None = None
    if world:
        names: set[str] = set(dataset.filter_contents([RIG]).reader(index="frame_index").schema().names)
        rotation = next((c for c in (f"{RIG}:Transform3D:quaternion", f"{RIG}:Transform3D:mat3x3") if c in names), None)
        if rotation is None:
            raise ValueError(f"{dataset.name}: {RIG} logs neither Transform3D:quaternion nor Transform3D:mat3x3")
    return LabelColumns(
        uv=tuple(f"{c}/pinhole/coco133_uv_projected:Points2D:positions" for c in cameras),
        uv_weight=tuple(f"{c}/pinhole/coco133_uv_projected:simplecv.KeypointConfidence2D:confidences" for c in cameras),
        confidence=(f"{HANDS}/left/confidence:Scalars:scalars", f"{HANDS}/right/confidence:Scalars:scalars"),
        score=None if min_score is None else (f"{HANDS}/left/scores:pred_score_quality", f"{HANDS}/right/scores:pred_score_quality"),
        xyz=f"{COCO_XYZ}:Points3D:positions" if world else None,
        xyz_weight=f"{COCO_XYZ}:simplecv.KeypointConfidence3D:confidences" if world else None,
        rig_translation=f"{RIG}:Transform3D:translation" if world else None,
        rig_rotation=rotation,
        meshes=(f"{MESH_ENTITIES[0]}:Mesh3D:vertex_positions", f"{MESH_ENTITIES[1]}:Mesh3D:vertex_positions") if meshed else None,
    )


def label_fields(columns: LabelColumns, keynet: bool) -> dict[str, Field]:
    """One ``Field`` per label column, keyed by the column name; KeyNet's world, trust and mesh columns carry ``KEYNET_WINDOW``."""
    windowed: set[str] = set(columns.keynet_windowed()) if keynet else set()
    return {name: Field(name, decode=RowValues(), window=KEYNET_WINDOW if name in windowed else None) for name in columns.all()}


@dataclass(frozen=True, slots=True)
class LabelRows:
    """Label inputs of k frames of one segment as dense arrays, ``dense_rows`` style: NaN values and a False ``has_*`` where a frame
    lacks the column (or a non-KeyNet frame was not read)."""

    frames: Int64[ndarray, "k"]
    """Strictly increasing ``frame_index`` values."""
    columns: dict[str, tuple[Float32[ndarray, "k ..."], Bool[ndarray, "k"]]]
    """Column name -> (values, has a row of the expected length)."""

    def values(self, column: str) -> Float32[ndarray, "k ..."]:
        return self.columns[column][0]

    def has(self, column: str) -> Bool[ndarray, "k"]:
        return self.columns[column][1]

    def scalar(self, column: str) -> Float32[ndarray, "k"]:
        """First value per frame; NaN where none (``rerun_source._scalar``)."""
        return self.columns[column][0][:, 0]


SHAPES: dict[str, tuple[int, ...]] = {
    "Points2D:positions": (133, 2), "KeypointConfidence2D:confidences": (133,), "Points3D:positions": (133, 3), "KeypointConfidence3D:confidences": (133,),
    "Scalars:scalars": (1,), "pred_score_quality": (1,), "Transform3D:translation": (3,), "Transform3D:quaternion": (4,), "Transform3D:mat3x3": (9,),
}
"""Row shape per label component; mesh vertices have a per-dataset count (``mesh_shape``)."""


def _shape(column: str, mesh_vertices: int) -> tuple[int, ...]:
    if column.endswith("Mesh3D:vertex_positions"):
        return (mesh_vertices, 3)
    return next(shape for suffix, shape in SHAPES.items() if column.endswith(suffix))


def rows_from_table(table: pa.Table, columns: Sequence[str]) -> LabelRows:
    """A per-segment reader table (rows on ``frame_index``) as ``LabelRows`` (``dense_rows`` per column; a missing column has no rows)."""
    mesh_vertices: int = max((int(table[c].combine_chunks().value_lengths().fill_null(0).to_numpy(zero_copy_only=False).max(initial=0))
                              for c in columns if c.endswith("Mesh3D:vertex_positions") and c in table.column_names), default=0)
    frames: Int64[ndarray, "k"] = np.asarray(table["frame_index"].to_numpy(zero_copy_only=False), dtype=np.int64)
    out: dict[str, tuple[ndarray, ndarray]] = {}
    for column in columns:
        shape: tuple[int, ...] = _shape(column, mesh_vertices)
        if column not in table.column_names:
            out[column] = (np.full((len(frames), *shape), np.nan, dtype=np.float32), np.zeros(len(frames), dtype=bool))
        elif ":Transform3D:" in column:  # one fixed-size item per row (``keynet_rerun._world_from_rig`` reads them so)
            values = list_rows(table[column], shape[0])
            out[column] = (values, np.isfinite(values).all(axis=1))
        elif shape == (1,):  # scalars: ``_scalar`` (first value, NaN where null or empty)
            values: Float32[ndarray, "k"] = _scalar(table[column])
            out[column] = (values[:, None], ~np.isnan(values))
        else:
            dense, ok = dense_rows(table[column], shape[0], inner=shape[1] if len(shape) > 1 else 1)
            out[column] = (dense, ok)
    return LabelRows(frames=frames, columns=out)


def rows_from_samples(frames: Sequence[int], samples: Sequence[Mapping[str, object]], columns: Sequence[str], windows: dict[str, tuple[int, ...]],
                      mesh_vertices: int = 0) -> LabelRows:
    """Dataloader samples of one segment (their ``frame_index``; each sample maps a label column to its ``RowValues``, other keys such as
    the cameras are ignored) as ``LabelRows`` over every frame any window reads. A frame read by several samples holds the same row in
    each. ``mesh_vertices``: the dataset's mesh vertex count (its topology), so a group without any finite mesh still reads as meshless."""
    values: list[dict[str, tuple[ndarray, ...]]] = [{c: sample[c] for c in columns} for sample in samples]  # pyrefly: ignore[bad-assignment]
    every: Int64[ndarray, "k"] = np.unique(np.asarray([f + offset for f in frames for offset in {o for w in windows.values() for o in w} | {0}], dtype=np.int64))
    position: dict[int, int] = {int(f): i for i, f in enumerate(every.tolist())}
    out: dict[str, tuple[ndarray, ndarray]] = {}
    for column in columns:
        shape: tuple[int, ...] = _shape(column, mesh_vertices)
        size: int = int(np.prod(shape))
        dense: ndarray = np.full((len(every), size), np.nan, dtype=np.float32)
        ok: ndarray = np.zeros(len(every), dtype=bool)
        offsets: tuple[int, ...] = windows.get(column, (0,))
        for frame, sample in zip(frames, values, strict=True):
            for offset, row in zip(offsets, sample[column], strict=True):
                if size and len(row) == size:
                    at: int = position[frame + offset]
                    dense[at], ok[at] = row, True
        out[column] = (dense.reshape(len(every), *shape), ok)
    return LabelRows(frames=every, columns=out)


def hand_trust(rows: LabelRows, columns: LabelColumns, min_score: float | None) -> Bool[ndarray, "k 2"]:
    """Per frame and hand: the stored confidence is positive and, where the dataset scores its fits, the score reaches ``min_score``."""
    trusted: Bool[ndarray, "k 2"] = np.ones((len(rows.frames), 2), dtype=bool)
    for side in range(2):
        trusted[:, side] &= np.nan_to_num(rows.scalar(columns.confidence[side])) > 0
        if columns.score is not None and min_score is not None:
            trusted[:, side] &= np.nan_to_num(rows.scalar(columns.score[side])) >= min_score
    return trusted


def mesh_rows(rows: LabelRows, columns: LabelColumns, at: Int64[ndarray, "m"] | slice = slice(None)) -> tuple[Float32[ndarray, "m 2 v 3"], Bool[ndarray, "m 2"]]:
    """Both hands' mesh vertices on rows ``at`` and where a whole finite mesh exists (``mesh_views.mesh_vertices``)."""
    if columns.meshes is None:
        raise ValueError("these label columns hold no meshes")
    sides = [rows.values(m)[at] for m in columns.meshes]
    return np.stack(sides, axis=1), np.stack([rows.has(m)[at] & np.isfinite(v).all(axis=(1, 2)) for m, v in zip(columns.meshes, sides, strict=True)], axis=1)


def world_from_rig(rows: LabelRows, columns: LabelColumns) -> Float32[ndarray, "k 4 4"]:
    """The rig pose per frame, as ``keynet_rerun._world_from_rig``; NaN where missing."""
    if columns.rig_rotation is None or columns.rig_translation is None:
        raise ValueError("these label columns hold no rig pose")
    out: Float32[ndarray, "k 4 4"] = np.zeros((len(rows.frames), 4, 4), dtype=np.float32)
    out[:, 3, 3] = 1.0
    rotation: Float32[ndarray, "k r"] = rows.values(columns.rig_rotation)
    out[:, :3, :3] = rotation_from_quaternion_xyzw(rotation) if columns.rig_rotation.endswith("quaternion") else column_major_3x3(rotation)
    out[:, :3, 3] = rows.values(columns.rig_translation)
    out[~np.isfinite(out).all(axis=(1, 2))] = np.nan
    return out


def segment_statics(dataset: DatasetEntry, segments: Sequence[str], entities: Sequence[str]) -> dict[str, pa.Table]:
    """Every segment's static row of ``entities`` (camera transforms, lenses, resolutions) from one query per 256 segments."""
    out: dict[str, pa.Table] = {}
    for first in range(0, len(segments), 256):
        batch: list[str] = list(segments[first : first + 256])
        table: pa.Table = dataset.filter_segments(batch).filter_contents(list(entities)).reader(index=None).to_arrow_table()
        ids: list[str] = table["rerun_segment_id"].to_pylist()
        for row, segment in enumerate(ids):
            out[segment] = table.slice(row, 1)
    if missing := sorted(set(segments) - set(out)):
        raise ValueError(f"{len(missing)} segments have no static row, e.g. {missing[:3]}")
    return out


def segment_phi(segment_table: pa.Table, segments: Sequence[str]) -> dict[str, float]:
    """phi per segment from the ``hand_stats`` layer's property column.

    Raises:
        ValueError: If the layer is missing for any segment (register it with ``tools/hand_stats_layer.py``).
    """
    if PHI_COLUMN not in segment_table.column_names:
        raise ValueError(f"the segment table has no {PHI_COLUMN}: register the hand_stats layer (tools/hand_stats_layer.py)")
    values: dict[str, float | None] = dict(zip(segment_table["rerun_segment_id"].to_pylist(),
                                               [v[0] if v else None for v in segment_table[PHI_COLUMN].to_pylist()], strict=True))
    if missing := [s for s in segments if values.get(s) is None]:
        raise ValueError(f"{len(missing)} segments lack the hand_stats layer, e.g. {missing[:3]}")
    return {s: float(values[s]) for s in segments}  # pyrefly: ignore[bad-argument-type]


__all__ = ("HANDS", "KEYNET_WINDOW", "WINDOW_REACH", "LabelColumns", "LabelRows", "RowValues", "hand_trust", "label_columns", "label_fields", "mesh_rows",
           "rows_from_samples", "rows_from_table", "segment_phi", "segment_statics", "dense_rows", "world_from_rig")
