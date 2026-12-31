"""Shared RRD layer scanning and validation for raw cleanup and standalone layer writers."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun.chunk as rrc

from dataforge.clocks import frame_times


@dataclass(frozen=True, slots=True)
class LayerSpec:
    """Expected properties and static/temporal components for a valid layer recording."""

    properties: Mapping[str, str] = field(default_factory=dict)
    """Expected scalar ``property:<key>`` values (for example ``{"soma:lod": "xlo"}``)."""
    temporal_components: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Required non-empty temporal components per entity, validated against ``frame_index`` and ``video_time``."""
    static_components: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    """Required non-empty static components per entity."""
    require_temporal: bool = True
    """Whether the layer must contain at least one temporal row."""
    label_fps: int | None = None
    """For a layer of labels on some of the base's frames: the rate of the clock ``frame_index`` counts. Every temporal component
    must then have the same rows, each at ``frame_index / label_fps`` seconds; None demands a row on every frame of the base."""


@dataclass(frozen=True, slots=True)
class RrdScan:
    """Named summary of one RRD file scanned for layer validation."""

    recording_id: str | None
    """First recording ID stored in the file, or None when no recording header exists."""
    properties: dict[str, object]
    """Scalar recording properties keyed without the ``property:`` prefix."""
    static_components: dict[str, set[str]]
    """Non-empty static component names grouped by entity path."""
    temporal_rows: dict[str, int]
    """Total temporal row counts grouped by entity path."""
    clocks: dict[str, list[tuple[np.ndarray, np.ndarray]]]
    """``(frame_index, video_time_ns)`` chunks grouped by temporal entity path."""
    temporal_components: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]]
    """``(frame_index, video_time_ns)`` chunks grouped by non-empty ``(entity, component)``."""


def _non_empty(col: pa.Array) -> bool:
    if col.null_count or not len(col):
        return False
    if isinstance(col, (pa.ListArray, pa.LargeListArray)):
        return bool((np.diff(col.offsets.to_numpy(zero_copy_only=False)) > 0).all())
    return col.type.list_size > 0 if isinstance(col, pa.FixedSizeListArray) else True


def _sorted_clock(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    idx: np.ndarray = np.concatenate([p[0] for p in parts])
    times: np.ndarray = np.concatenate([p[1] for p in parts])
    order: np.ndarray = np.argsort(idx)
    return idx[order], times[order]


def scan_rrd(path: Path) -> RrdScan:
    """Read recording metadata, properties, static components, and temporal clocks from one RRD."""
    reader = rrc.RrdReader(path)
    recs = reader.recordings()
    recording_id: str | None = recs[0].recording_id if recs else None
    pchunks: list[rrc.Chunk] = []
    statics: dict[str, set[str]] = {}
    rows: dict[str, int] = {}
    clocks: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    comps: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for ch in reader.store().stream().to_chunks():
        ent, batch = ch.entity_path, ch.to_record_batch()
        if ent.startswith("/__properties"):
            pchunks.append(ch)
        elif not ch.timeline_names:
            statics.setdefault(ent, set()).update(
                c for c in batch.schema.names if c != "rerun.controls.RowId" and _non_empty(batch.column(c))
            )
        else:
            rows[ent] = rows.get(ent, 0) + ch.num_rows
            if {"frame_index", "video_time"} <= set(batch.schema.names) and not (
                batch.column("frame_index").null_count or batch.column("video_time").null_count
            ):
                pair = (
                    batch.column("frame_index").to_numpy(zero_copy_only=False),
                    batch.column("video_time").cast(pa.duration("ns")).cast(pa.int64()).to_numpy(zero_copy_only=False),
                )
                clocks.setdefault(ent, []).append(pair)
                for col_name in set(batch.schema.names) - {"rerun.controls.RowId", "frame_index", "video_time"}:
                    if _non_empty(batch.column(col_name)):
                        comps.setdefault((ent, col_name), []).append(pair)
    tbl = rrc.ChunkStore.from_chunks(pchunks).reader(index=None, contents="/__properties/**").to_arrow_table() if pchunks else None
    raw_props: dict[str, object] = tbl.to_pylist()[0] if tbl is not None and tbl.num_rows else {}
    props: dict[str, object] = {
        k.removeprefix("property:"): v[0]
        for k, v in raw_props.items()
        if k.startswith("property:") and isinstance(v, list) and len(v) == 1
    }
    return RrdScan(
        recording_id=recording_id,
        properties=props,
        static_components=statics,
        temporal_rows=rows,
        clocks=clocks,
        temporal_components=comps,
    )


def _base_clock(base: Path, recording_id: str, *, need_times: bool) -> tuple[str | None, int | None, np.ndarray | None]:
    """Read frame count and (optionally) validated monotonic ``video_time`` from a base layer."""
    if not base.is_file() or not base.stat().st_size:
        return "missing base layer", None, None
    scan: RrdScan = scan_rrd(base)
    if scan.recording_id != recording_id:
        return f"base wrong recording_id {scan.recording_id!r}, expected {recording_id!r}", None, None
    num_frames: object = scan.properties.get("capture:num_frames")
    if not isinstance(num_frames, int) or num_frames <= 0:
        return f"base missing positive capture:num_frames ({num_frames!r})", None, None
    if not need_times:
        return None, num_frames, None
    wanted: np.ndarray = np.arange(num_frames, dtype=np.int64)
    clocks_ok: list[np.ndarray] = [
        st for parts in scan.clocks.values() for si, st in (_sorted_clock(parts),) if np.array_equal(si, wanted)
    ]
    if not clocks_ok:
        return f"base missing frame clock for 0..{num_frames - 1}", None, None
    for st in clocks_ok:
        if st[0] < 0 or (len(st) > 1 and not (np.diff(st) > 0).all()) or not np.array_equal(clocks_ok[0], st):
            return "base has invalid or disagreeing video_time clock", None, None
    return None, num_frames, clocks_ok[0]


def layer_problem(
    target: Path,
    *,
    recording_id: str,
    spec: LayerSpec,
    expected_times_ns: np.ndarray | None = None,
    expected_frames: np.ndarray | None = None,
    base: Path | None = None,
) -> str | None:
    """Return a reason ``target`` does not satisfy ``spec`` for ``recording_id``, or None when valid.

    ``expected_frames`` are the label frames of a ``label_fps`` layer; without them its components only have to agree.
    """
    if not target.is_file() or not target.stat().st_size:
        return "no file"
    try:
        n_frames: int | None
        times_ns: np.ndarray | None
        if base is not None:
            base_err, n_frames, times_ns = _base_clock(base, recording_id, need_times=bool(spec.temporal_components) and spec.label_fps is None)
            if base_err is not None:
                return base_err
        else:
            times_ns = expected_times_ns
            n_frames = None if times_ns is None else len(times_ns)
        scan: RrdScan = scan_rrd(target)
        if scan.recording_id != recording_id:
            return f"wrong recording_id {scan.recording_id!r}, expected {recording_id!r}"
        if spec.properties:
            stale: list[str] = [
                f"{k} {scan.properties.get(k)!r}, expected {v!r}"
                for k, v in spec.properties.items()
                if scan.properties.get(k) != v
            ]
            if stale:
                return f"older layout: {'; '.join(stale)}"
        if spec.require_temporal and not scan.temporal_rows:
            return "no temporal data"
        for ent, required in spec.static_components.items():
            missing: list[str] = [c for c in required if c not in scan.static_components.get(ent, set())]
            if missing:
                return f"missing static {ent} components {missing}"
        if spec.temporal_components and spec.label_fps is not None:
            frames: np.ndarray | None = expected_frames
            for ent, required in spec.temporal_components.items():
                for comp in required:
                    parts = scan.temporal_components.get((ent, comp))
                    if not parts:
                        return f"missing temporal component {ent}:{comp}"
                    si, st = _sorted_clock(parts)
                    frames = si if frames is None else frames
                    if not np.array_equal(si, frames):
                        return f"{ent}:{comp} has {len(si)} rows, not the {len(frames)} label frames"
                    if not np.array_equal(st, frame_times(si, spec.label_fps)):
                        return f"mismatched video_time for {ent}:{comp}"
        elif spec.temporal_components:
            if not n_frames or n_frames <= 0 or times_ns is None or len(times_ns) != n_frames:
                return "missing expected frame count or video_time clock"
            wanted: np.ndarray = np.arange(n_frames, dtype=np.int64)
            for ent, required in spec.temporal_components.items():
                for comp in required:
                    parts = scan.temporal_components.get((ent, comp))
                    if not parts:
                        return f"missing temporal component {ent}:{comp}"
                    si, st = _sorted_clock(parts)
                    if not np.array_equal(si, wanted):
                        return f"incomplete frames for {ent}:{comp}"
                    if not np.array_equal(st, times_ns):
                        return f"mismatched video_time for {ent}:{comp}"
        elif n_frames is not None and n_frames > 0 and all(c != n_frames for c in scan.temporal_rows.values()):
            return f"incomplete frames ({min(scan.temporal_rows.values())}, expected {n_frames})"
    except (OSError, RuntimeError, ValueError) as error:
        return f"unreadable rrd ({error})"
    return None
