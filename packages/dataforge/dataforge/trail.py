"""The ``trail`` layer: the recent-motion trail of each moving rig of a worn dataset, derived from its registered poses.

A rig dataset's gt or slam layer writes ``/world/runs/<source>/trail`` itself (``logging_toolkit.log_gt_path``). A worn
dataset's headset pose lives on its rig node only, so this one generic step reads every temporal ``Transform3D`` on a
``/world/rig_NN`` node the dataset names (``trail_rigs``) from the segment's layer files and writes
``/world/runs/rig_NN/trail`` (a row per pose, at most 30 a second), plus ``/world/runs/rig_NN/trajectory`` (the whole path,
a pose per row) for a rig that travels more than ``WALK_SPAN_M``, plus ``/world/runs/rig_NN/follow``, the level follow frame
a chase view is rooted at (``simplecv.rerun_follow_frame``), when the layers state the world's axes at the root. It never rewrites a base or pose layer (exoego §3: each column has one writer); its blueprints show the
trail through a cursor-relative window (trails plan, 2026-12-01).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rrc
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.rerun_follow_frame import level_follow_rotations

from dataforge import schema, writing
from dataforge.logging_toolkit import gt_span_bounds, log_path_spans, log_trail_spans

TRAIL_LAYER: str = "trail"
"""Layer name of the derived trails."""
WALK_SPAN_M: float = 1.0
"""A rig whose positions span more than this also gets its whole path, for an Overview of where the wearer walked."""


VIEW_UP: int = 1
"""``ViewCoordinates`` code of an axis that points up (2 is down; 3-6 are right, left, forward, back)."""
VIEW_DOWN: int = 2
"""``ViewCoordinates`` code of an axis that points down."""


@dataclass(frozen=True, slots=True)
class RigTrack:
    """One rig's finite poses in the segment's layer files, time-sorted."""

    times_ns: Int64[ndarray, "n"]
    """``video_time`` of each pose."""
    xyz: Float64[ndarray, "n 3"]
    """Rig positions in the world."""
    forward_xyz: Float64[ndarray, "n 3"]
    """Where the rig looks in the world (its +z: an exoego rig frame is its reference camera's RDF frame); NaN rows where
    the layer carries no rotation."""


@dataclass(frozen=True, slots=True)
class RigTrail:
    """What the layer wrote for one rig."""

    rig: int
    """Rig index."""
    num_poses: int
    """Finite poses read."""
    span_m: float
    """Diagonal of its positions' bounding box, in metres."""
    num_spans: int
    """Stretches without a pause over ``logging_toolkit.GT_GAP_NS``."""


def rig_tracks(files: Sequence[Path], rigs: Sequence[int]) -> dict[int, RigTrack]:
    """The temporal poses of ``rigs``' nodes in the segment's layer files, finite positions only (a NaN row is a dropout).
    Only those nodes' translation and rotation columns are read, never a video or a mesh."""
    nodes: dict[str, int] = {schema.rig_path(rig): rig for rig in rigs}
    column: str = "Transform3D:translation"
    rotation_columns: tuple[str, str] = ("Transform3D:quaternion", "Transform3D:mat3x3")
    found: dict[int, list[tuple[Int64[ndarray, "k"], Float64[ndarray, "k 3"], Float64[ndarray, "k 3"]]]] = {}
    for path in files:
        stream = rrc.RrdReader(path).store().stream().filter(is_static=False, content=list(nodes), has_timeline=schema.TIMELINE)
        for chunk in stream.to_chunks():
            batch: pa.RecordBatch = chunk.to_record_batch()
            if column not in batch.schema.names:
                continue
            values: pa.ListArray = batch.column(column)
            posed: pa.BooleanArray = pa.array(values.value_lengths().fill_null(0).to_numpy(zero_copy_only=False) == 1)
            times: Int64[ndarray, "k"] = batch.column(schema.TIMELINE).filter(posed).cast(pa.int64()).to_numpy(zero_copy_only=False)
            xyz: Float64[ndarray, "k 3"] = values.filter(posed).flatten().flatten().to_numpy(zero_copy_only=False).astype(np.float64).reshape(-1, 3)
            forward: Float64[ndarray, "k 3"] = np.full_like(xyz, np.nan)
            for name in rotation_columns:
                if name not in batch.schema.names:
                    continue
                rotations: pa.ListArray = batch.column(name).filter(posed)
                rotated: Bool[ndarray, "k"] = rotations.value_lengths().fill_null(0).to_numpy(zero_copy_only=False) == 1
                flat: Float64[ndarray, "m d"] = (
                    rotations.filter(pa.array(rotated))
                    .flatten()
                    .flatten()
                    .to_numpy(zero_copy_only=False)
                    .astype(np.float64)
                    .reshape(int(rotated.sum()), -1)
                )
                if name == "Transform3D:quaternion":
                    forward[rotated] = Rotation.from_quat(flat).as_matrix()[:, :, 2]
                else:
                    forward[rotated] = flat[:, 6:9]  # mat3x3 is column-major: its third column is the rig's +z
            found.setdefault(nodes[str(chunk.entity_path)], []).append((times, xyz, forward))
    tracks: dict[int, RigTrack] = {}
    for rig, parts in found.items():
        times_ns: Int64[ndarray, "n"] = np.concatenate([p[0] for p in parts])
        xyz_all: Float64[ndarray, "n 3"] = np.concatenate([p[1] for p in parts])
        forward_all: Float64[ndarray, "n 3"] = np.concatenate([p[2] for p in parts])
        finite: Bool[ndarray, "n"] = np.isfinite(xyz_all).all(axis=1)
        order: Int64[ndarray, "m"] = np.argsort(times_ns[finite], kind="stable")
        if order.size >= 2:
            tracks[rig] = RigTrack(times_ns[finite][order], xyz_all[finite][order], forward_all[finite][order])
    return tracks


def world_up(files: Sequence[Path]) -> tuple[float, float, float] | None:
    """The world's up axis as the layers' root ``ViewCoordinates`` states it; None when no layer states one with an up axis."""
    for path in files:
        stream = rrc.RrdReader(path).store().stream().filter(is_static=True, content="/", components="ViewCoordinates:xyz")
        for chunk in stream.to_chunks():
            for cell in chunk.to_record_batch().column("ViewCoordinates:xyz").to_pylist():
                codes: list[int] = list(cell[0]) if cell else []
                for axis, code in enumerate(codes):
                    if code in (VIEW_UP, VIEW_DOWN):
                        up: list[float] = [0.0, 0.0, 0.0]
                        up[axis] = 1.0 if code == VIEW_UP else -1.0
                        return (up[0], up[1], up[2])
    return None


def derive_trail(files: Sequence[Path], segment: str, target: Path, rigs: Sequence[int]) -> list[RigTrail]:
    """Write ``target``, the trail layer of ``segment``, from the poses of ``rigs`` in ``files``; a segment where none of
    them moves writes no file.

    Args:
        files: The segment's layer files (any that carry rig poses; the trail and preview layers are not read).
        rigs: The dataset's ``trail_rigs``.
        segment: The recording id the layer stacks onto.
        target: Where the layer goes (``writing.atomic_recording``).

    Returns:
        One record per rig that got a trail.
    """
    tracks: dict[int, RigTrack] = rig_tracks(files, rigs)
    if not tracks:
        return []
    up: tuple[float, float, float] | None = world_up(files)
    written: list[RigTrail] = []
    with writing.atomic_recording(target, recording_id=segment, send_properties=False) as recording:
        for rig, track in sorted(tracks.items()):
            times_ns: Int64[ndarray, "n"] = track.times_ns
            xyz: Float64[ndarray, "n 3"] = track.xyz
            source: str = schema.rig_source(rig)
            spans: list[tuple[int, int]] = gt_span_bounds(times_ns)
            log_trail_spans(recording, schema.trail_path(source), times_ns=times_ns, translations_xyz=xyz, spans=spans, frame_times_ns=None)
            span_m: float = float(np.linalg.norm(np.ptp(xyz, axis=0)))
            if span_m > WALK_SPAN_M:
                log_path_spans(recording, schema.trajectory_path(source), times_ns=times_ns, translations_xyz=xyz, spans=spans, frame_times_ns=None)
            rotated: Bool[ndarray, "n"] = np.isfinite(track.forward_xyz).all(axis=1)
            if up is not None and rotated.any():
                rr.send_columns(
                    schema.follow_path(source),
                    indexes=[rr.TimeColumn(schema.TIMELINE, duration=times_ns[rotated].astype("timedelta64[ns]"))],
                    columns=rr.Transform3D.columns(translation=xyz[rotated], mat3x3=level_follow_rotations(track.forward_xyz[rotated], up)),
                    recording=recording,
                )
            written.append(RigTrail(rig=rig, num_poses=int(times_ns.size), span_m=span_m, num_spans=len(spans)))
        recording.send_property(
            TRAIL_LAYER,
            rr.AnyValues(
                rigs=[w.rig for w in written],
                num_poses=[w.num_poses for w in written],
                span_m=[w.span_m for w in written],
                num_spans=[w.num_spans for w in written],
            ),
        )
    return written
