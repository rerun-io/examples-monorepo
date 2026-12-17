"""The ``trail`` layer: the recent-motion trail of each moving rig of a worn dataset, derived from its registered poses.

A rig dataset's gt or slam layer writes ``/world/runs/<source>/trail`` itself (``logging_toolkit.log_gt_path``). A worn
dataset's headset pose lives on its rig node only, so this one generic step reads every temporal ``Transform3D`` on a
``/world/rig_NN`` node the dataset names (``trail_rigs``) from the segment's layer files and writes
``/world/runs/rig_NN/trail`` (a row per pose, at most 30 a second), plus ``/world/runs/rig_NN/trajectory`` (the whole path,
a pose per row) for a rig that travels more than ``WALK_SPAN_M``, plus ``/world/runs/rig_NN/follow``, the level follow frame
a ``blueprints.FollowChase`` view is rooted at (``simplecv.rerun_follow_frame``), for a dataset that asks (``trail_follow``). It never rewrites a base or pose layer (exoego §3: each column has one writer); its blueprints show the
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
from simplecv.rerun_follow_frame import level_follow_rotations, look_headings

from dataforge import schema, writing
from dataforge.logging_toolkit import gt_span_bounds, log_path_spans, log_trail_spans
from dataforge.world_up import WorldUpAxis, stated_world_up, unit_vector

TRAIL_LAYER: str = "trail"
"""Layer name of the derived trails."""
WALK_SPAN_M: float = 1.0
"""A rig whose positions span more than this also gets its whole path, for an Overview of where the wearer walked."""


TRANSLATION: str = "Transform3D:translation"
"""The rig node's position column."""
QUATERNION: str = "Transform3D:quaternion"
"""The rig node's rotation, as most layers write it (xyzw)."""
MAT3X3: str = "Transform3D:mat3x3"
"""The rig node's rotation, as a matrix (column-major)."""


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


def _forward_axes(batch: pa.RecordBatch, posed: pa.BooleanArray) -> Float64[ndarray, "k 3"]:
    """The rig's +z in the world at each posed row: from its quaternion or its mat3x3, NaN where the row has neither."""
    count: int = int(np.count_nonzero(posed.to_numpy(zero_copy_only=False)))
    forward: Float64[ndarray, "k 3"] = np.full((count, 3), np.nan)
    for name in (QUATERNION, MAT3X3):
        if name not in batch.schema.names:
            continue
        rotations: pa.ListArray = batch.column(name).filter(posed)
        rotated: Bool[ndarray, "k"] = rotations.value_lengths().fill_null(0).to_numpy(zero_copy_only=False) == 1
        flat: Float64[ndarray, "m d"] = (
            rotations.filter(pa.array(rotated)).flatten().flatten().to_numpy(zero_copy_only=False).astype(np.float64).reshape(int(rotated.sum()), -1)
        )
        # mat3x3 is column-major: its third column is the rig's +z.
        forward[rotated] = Rotation.from_quat(flat).as_matrix()[:, :, 2] if name == QUATERNION else flat[:, 6:9]
    return forward


def rig_tracks(stores: Sequence[rrc.LazyStore], rigs: Sequence[int]) -> dict[int, RigTrack]:
    """The temporal poses of ``rigs``' nodes in the segment's layers, finite positions only (a NaN row is a dropout).
    Only those nodes' translation and rotation columns are read, never a video or a mesh."""
    nodes: dict[str, int] = {schema.rig_path(rig): rig for rig in rigs}
    found: dict[int, list[tuple[Int64[ndarray, "k"], Float64[ndarray, "k 3"], Float64[ndarray, "k 3"]]]] = {}
    for store in stores:
        stream = store.stream().filter(
            is_static=False, content=list(nodes), components=[TRANSLATION, QUATERNION, MAT3X3], has_timeline=schema.TIMELINE
        )
        for chunk in stream.to_chunks():
            batch: pa.RecordBatch = chunk.to_record_batch()
            if TRANSLATION not in batch.schema.names:  # a chunk that carries only the rotation
                continue
            values: pa.ListArray = batch.column(TRANSLATION)
            posed: pa.BooleanArray = pa.array(values.value_lengths().fill_null(0).to_numpy(zero_copy_only=False) == 1)
            times: Int64[ndarray, "k"] = batch.column(schema.TIMELINE).filter(posed).cast(pa.int64()).to_numpy(zero_copy_only=False)
            xyz: Float64[ndarray, "k 3"] = values.filter(posed).flatten().flatten().to_numpy(zero_copy_only=False).astype(np.float64).reshape(-1, 3)
            found.setdefault(nodes[str(chunk.entity_path)], []).append((times, xyz, _forward_axes(batch, posed)))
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


def derive_trail(files: Sequence[Path], segment: str, target: Path, rigs: Sequence[int], *, follow: bool = False) -> list[RigTrail]:
    """Write ``target``, the trail layer of ``segment``, from the poses of ``rigs`` in ``files``; a segment where none of
    them moves writes no file.

    Args:
        files: The segment's layer files (any that carry rig poses; the trail and preview layers are not read).
        rigs: The dataset's ``trail_rigs``.
        segment: The recording id the layer stacks onto.
        target: Where the layer goes (``writing.atomic_recording``).
        follow: Also write each rig's level follow frame (the dataset's ``trail_follow``).

    Returns:
        One record per rig that got a trail.

    Raises:
        ValueError: ``follow`` is asked for, but the layers state no up axis at the root or a rig carries no rotation.
    """
    stores: list[rrc.LazyStore] = [rrc.RrdReader(path).store() for path in files]
    tracks: dict[int, RigTrack] = rig_tracks(stores, rigs)
    if not tracks:
        return []
    up: WorldUpAxis | None = stated_world_up(stores) if follow else None
    if follow and up is None:
        raise ValueError(f"{segment}: a follow frame needs the world's up axis, and no layer states a root ViewCoordinates")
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
            if up is not None:
                rotated: Bool[ndarray, "n"] = np.isfinite(track.forward_xyz).all(axis=1)
                if not rotated.any():
                    raise ValueError(f"{segment}: {schema.rig_path(rig)} carries no rotation, so it has no heading to follow")
                up_xyz: tuple[float, float, float] = unit_vector(up)
                headings: Float64[ndarray, "m 3"] = look_headings(track.forward_xyz[rotated], up_xyz, times_ns[rotated])
                # Every pose, not spans like the trail: the eye rides this frame and must not jump at a gap.
                rr.send_columns(
                    schema.follow_path(source),
                    indexes=[rr.TimeColumn(schema.TIMELINE, duration=times_ns[rotated].astype("timedelta64[ns]"))],
                    columns=rr.Transform3D.columns(translation=xyz[rotated], mat3x3=level_follow_rotations(headings, up_xyz)),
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
