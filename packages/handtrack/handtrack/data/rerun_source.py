"""DetNet producers on the Rerun 0.44 dataloader: catalog -> NVDEC grey + letterbox on the GPU, labels fetched with the frames.

One ``RerunIterableDataset`` per training dataset samples a frozen ``Curation`` (``sampled_curation``) with a seeded ``BlockShuffle``,
so each pass's order is reproducible. ``KeyedBatchNvdecDecoder`` decodes each fetched GOP window and names the (segment, frame) it
answers, and labels it from label ``Field``s fetched in the same block (``data.label_fields``): the 2D-keypoint datasets (GSI,
Gen-HumanEgo, HO-Cap) from their stored keypoints, the hand-model datasets (UmeTrack, SHOW3D) from the forward kinematics of their hand
poses (``data.segment_labels``).
"""

import dataclasses
import datetime
import hashlib
import itertools
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.experimental.dataloader import BlockShuffle, DataSource, Field, RerunIterableDataset
from rerun.experimental.spans import Curation
from simplecv.catalog_video_codec import CatalogCodecName
from simplecv.rerun_dataloader import KeyedFrame
from torch import Tensor

from handtrack.data.augment import DetNetAugment, augment_detnet
from handtrack.data.batches import DetNetBatch
from handtrack.data.catalog import HandColumns, _generic_model, hand_columns, hand_rows, layout_for
from handtrack.data.echo import Producer
from handtrack.data.hocap import hocap_hands
from handtrack.data.label_fields import (
    HandStatics,
    LabelColumns,
    LabelRows,
    hand_statics,
    hand_trust,
    keynet_window,
    label_columns,
    label_fields,
    mesh_rows,
    rows_from_samples,
    segment_statics,
    world_from_rig,
)
from handtrack.data.segment_labels import segment_labels
from handtrack.data.stream import DetNetSamples, ImageHands, detnet_samples
from handtrack.geometry.camera import CameraRig
from handtrack.geometry.letterbox import Letterbox, detnet_letterbox, detnet_pooled
from handtrack.labels.coco2d import coco133_hands
from handtrack.labels.crops import scale_intensity

LabelKind = Literal["hand_model", "coco133", "coco133_mesh", "coco133_mano"]
"""coco133_mesh: coco133 plus the hand meshes (``data.mesh_views``): mesh trust, mesh circles and hand-on-hand visibility.
coco133_mano: HO-Cap (``data.hocap``): per camera ``coco133_uv``, a hand trusted where MANO fits it; an untrusted hand is PARTIAL and the
image stays."""
SIDES: tuple[str, str] = ("left", "right")


@dataclass(frozen=True, slots=True)
class SourceSpec:
    """One training dataset as the producer reads it."""

    dataset: str
    """Catalog dataset name."""
    dataset_index: int
    """Position in the batch source's dataset list (``DetNetBatch.dataset``)."""
    cameras: tuple[str, ...]
    """Camera entities ``/world/rig_NN/cam_MM``; the video is at ``<camera>/pinhole/video``."""
    codec: CatalogCodecName
    labels: LabelKind
    camera_offset: int
    """First camera id of this dataset in ids unique across datasets."""
    min_score: float | None = None
    """coco133 only: a hand is trusted when its ``scores:pred_score_quality`` reaches this (None: the dataset has no score)."""


MAX_CIRCLE_RADIUS: float = 0.5
"""Largest usable target radius, in image widths. A few SHOW3D hands right at a fisheye lens project to circles tens of image
widths wide (radius up to 33); in the squared circle loss one of them outweighs millions of ordinary targets."""
CENTRE_MARGIN: float = 0.5
"""How far outside the image, in image widths/heights, a target centre may lie."""


DATASET_SPECS: dict[str, tuple[tuple[str, ...], CatalogCodecName, LabelKind, int, float | None]] = {
    "dataforge-umetrack": (tuple(f"/world/rig_00/cam_0{i}" for i in range(4)), "av1", "hand_model", 0, None),
    "dataforge-show3d": (("/world/rig_01/cam_00", "/world/rig_01/cam_01"), "av1", "hand_model", 4, None),
    "gsi-six-view": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "hevc", "coco133", 8, None),
    "dataforge-gen-humanego-subset": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "h264", "coco133", 14, 0.8),
    "dataforge-hot3d-quest3": (("/world/rig_00/cam_00", "/world/rig_00/cam_01"), "av1", "hand_model", 6, None),
    "dataforge-hocap": (tuple(f"/world/rig_0{i}/cam_00" for i in range(8)), "av1", "coco133_mano", 32, None),
    "dataforge-gsi-robocap": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "hevc", "coco133", 20, None),
    "dataforge-gen-humanego": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "h264", "coco133_mesh", 26, 0.8),
}
"""Datasets the producers read: cameras, codec, label path, first unique camera id, and the coco133 trust score.
HOT3D is evaluation only (its catalog split has no training segments)."""


def source_spec(dataset: str, dataset_index: int) -> SourceSpec:
    """DetNet's view of ``dataset``: every camera as stored."""
    cameras, codec, labels, camera_offset, min_score = DATASET_SPECS[dataset]
    return SourceSpec(dataset, dataset_index, cameras, codec, labels, camera_offset, min_score)


@dataclass(frozen=True, slots=True)
class FrameLabels:
    """Every camera's labels for each frame of one segment (frames indexed by ``frame_index``)."""

    image_valid: Bool[Tensor, "f c"]
    hand_label: Int64[Tensor, "f c 2"]
    circles: Float32[Tensor, "f c 2 3"]
    net_xy: Float32[Tensor, "f c 2 21 2"]
    in_front: Bool[Tensor, "f c 2 21"]


def _video_field(camera: str) -> str:
    return f"{camera}/pinhole/video:VideoStream:sample"


def camera_field(spec: SourceSpec, camera: int, device: torch.device) -> Field:
    """Camera ``camera``'s DetNet image ``Field``: the source stream converted to RGB, grey, and DetNet's pooled input (``detnet_pooled``)."""
    from simplecv.ops.gpu_image import grey_from_rgb
    from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder

    def to_pooled(frames: UInt8[Tensor, "n 3 h w"]) -> UInt8[Tensor, "n 120 160"]:
        return detnet_pooled(grey_from_rgb(frames))

    return Field(_video_field(spec.cameras[camera]), decode=KeyedBatchNvdecDecoder(spec.codec, device, max_frames_per_call=NVDEC_SLICE, transform=to_pooled))


def hand_row_labels(spec: SourceSpec, columns: HandColumns, rows: LabelRows, statics: HandStatics) -> FrameLabels:
    """UmeTrack / SHOW3D labels of the k frames of ``rows`` (``label_fields.LabelRows``, one segment): the forward kinematics of the hand
    poses with the segment's hand profile through our lens models (``segment_labels``), without meshes."""
    hands = hand_rows({column: rows.values(column) for column in columns.all()}, columns, statics.model)
    labels = segment_labels(hands, statics.rig, statics.letterboxes, np.arange(len(rows.frames), dtype=np.int64),
                            layout_for(spec.dataset).pose_gated, mesh_labels=False)
    return FrameLabels(image_valid=labels.image_valid, hand_label=labels.hand_label, circles=labels.circles, net_xy=labels.projection.net_xy,
                       in_front=labels.projection.in_front)


def _empty_labels(frames: int, cameras: int) -> FrameLabels:
    return FrameLabels(
        image_valid=torch.zeros((frames, cameras), dtype=torch.bool), hand_label=torch.zeros((frames, cameras, 2), dtype=torch.int64),
        circles=torch.full((frames, cameras, 2, 3), torch.nan), net_xy=torch.full((frames, cameras, 2, 21, 2), torch.nan),
        in_front=torch.zeros((frames, cameras, 2, 21), dtype=torch.bool),
    )


def frame_rows(dataset, segment: str, entities: Sequence[str], frames: Int64[ndarray, "n"] | None = None) -> pa.Table:
    """One segment's rows on ``frame_index`` for ``entities``; only the given frames when ``frames`` is set (filtered on the server)."""
    reader = dataset.filter_segments([segment]).filter_contents(list(entities)).reader(index="frame_index")
    if frames is not None:
        import datafusion

        reader = reader.filter(datafusion.functions.in_list(datafusion.col("frame_index"), [datafusion.lit(int(f)) for f in frames]))
    return reader.to_arrow_table()


def static_entities(spec: SourceSpec) -> list[str]:
    """The per-segment static entities the labels read: each camera's lens and resolution, and for mesh or KeyNet labels its pose."""
    return [*spec.cameras, *(f"{c}/pinhole" for c in spec.cameras)]


def coco133_row_labels(spec: SourceSpec, columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"] | None) -> FrameLabels:
    """Labels of the k frames of ``rows`` (``label_fields.LabelRows``, one segment): the stored lens-aware ``coco133_uv_projected``
    keypoints and the per-hand trust columns; with ``coco133_mesh`` also the hand meshes (``data.mesh_views``): a hand is trusted only
    with a finite mesh and a rig pose, its circle encloses the mesh, and keypoints behind the other hand do not count. ``coco133_mano``
    (HO-Cap): a hand without a MANO fit is PARTIAL (scored neither present nor absent) and the image still scores the other hand."""

    count: int = len(rows.frames)
    trusted: Bool[ndarray, "f 2"] = hand_trust(rows, columns, spec.min_score)
    resolutions: list[list[float]] = [statics[f"{camera}/pinhole:Pinhole:resolution"][0].as_py()[0] for camera in spec.cameras]
    letterboxes: list[Letterbox] = [detnet_letterbox(int(w), int(h)) for w, h in resolutions]
    out = _empty_labels(count, len(spec.cameras))
    if not count:
        return out
    hidden: Bool[Tensor, "f c 2 21"] | None = None
    circles: Float32[Tensor, "f c 2 3"] | None = None
    if spec.labels == "coco133_mesh":
        if faces is None:
            raise ValueError("mesh labels need the dataset's mesh faces")
        hidden, circles, mesh_trusted = _mesh_labels(spec, columns, rows, statics, faces)
        trusted &= mesh_trusted.numpy()
    for c in range(len(spec.cameras)):
        uv: Float32[ndarray, "f 133 2"] = rows.values(columns.uv[c]).copy()
        usable: Bool[ndarray, "f"] = rows.has(columns.uv[c]) & rows.has(columns.uv_weight[c])
        uv[~usable] = np.nan
        weight: Float32[ndarray, "f 133"] = np.where(usable[:, None], rows.values(columns.uv_weight[c]), np.float32(0.0))
        if spec.labels == "coco133_mano":
            hands = hocap_hands(torch.from_numpy(uv), torch.from_numpy(weight), torch.from_numpy(trusted), letterboxes[c])
            out.image_valid[:, c] = hands.image_valid & torch.from_numpy(usable)
        else:
            hands = coco133_hands(torch.from_numpy(uv), torch.from_numpy(weight), torch.from_numpy(trusted), letterboxes[c],
                                  hidden=None if hidden is None else hidden[:, c])
            out.image_valid[:, c] = hands.image_valid
        out.hand_label[:, c] = hands.hand_label
        out.circles[:, c] = hands.circles if circles is None else circles[:, c]
        out.net_xy[:, c] = hands.net_xy
        out.in_front[:, c] = hands.in_front
    return out


def mesh_in_cameras(cameras: tuple[str, ...], where: str, columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"]
                    ) -> tuple[CameraRig, Float32[Tensor, "f c 2 v 3"], Bool[Tensor, "f c 2 21"], Bool[Tensor, "f 2"]]:
    """Both hand meshes in every camera of the rig, the keypoints hidden by the other hand's mesh, and per-hand mesh trust (a whole finite
    mesh and a rig pose): the shared start of the DetNet circles (``_mesh_labels``) and the detector's mesh boxes."""
    from handtrack.data.keynet_rerun import coco3d_rig, coco_landmarks, palm_coefficients  # keynet_rerun imports this module
    from handtrack.data.mesh_views import hidden_by_other_hand, to_cameras

    rig, _ = coco3d_rig(statics, cameras, where)
    pose: Float32[Tensor, "f 4 4"] = torch.from_numpy(world_from_rig(rows, columns))
    posed: Bool[Tensor, "f"] = torch.isfinite(pose).all(dim=-1).all(dim=-1)
    stacked, finite = mesh_rows(rows, columns)
    xyz, xyz_weight = columns.world()
    weight: Float32[ndarray, "f 133"] = np.where((rows.has(xyz) & rows.has(xyz_weight))[:, None], rows.values(xyz_weight), np.float32(0.0))
    points, _ = coco_landmarks(torch.from_numpy(rows.values(xyz)), torch.from_numpy(weight), palm_coefficients(_generic_model().landmark_rest_positions.float()))
    vertices_cam: Float32[Tensor, "f c 2 v 3"] = to_cameras(rig, pose, torch.from_numpy(stacked))
    hidden: Bool[Tensor, "f c 2 21"] = hidden_by_other_hand(to_cameras(rig, pose, points), vertices_cam, faces)
    return rig, vertices_cam, hidden, torch.from_numpy(finite) & posed[:, None]


def _mesh_labels(spec: SourceSpec, columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"]
                 ) -> tuple[Bool[Tensor, "f c 2 21"], Float32[Tensor, "f c 2 3"], Bool[Tensor, "f 2"]]:
    """The mesh part of ``coco133_row_labels``: hidden keypoints, mesh circles in the net frame and per-hand mesh trust (mesh and rig pose)."""
    from handtrack.data.mesh_views import mesh_circles

    rig, vertices_cam, hidden, trusted = mesh_in_cameras(spec.cameras, spec.dataset, columns, rows, statics, faces)
    circles: Float32[Tensor, "f c 2 3"] = mesh_circles(rig, vertices_cam, [detnet_letterbox(int(w), int(h)) for w, h in rig.image_size.tolist()])
    return hidden, circles, trusted


SPAN_FRAMES: int = 6
SPAN_EVERY: int = 60
MAX_SPANS: int = 25
"""``sampled_curation``: runs of 6 frames, one per 60 (3 fps at 30 fps), at most 25 per episode (150 frames)."""


def frame_spans(lo: int, hi: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Inclusive runs of ``SPAN_FRAMES`` frames inside [lo, hi], one per ``SPAN_EVERY`` frames (at least one, at most ``MAX_SPANS``),
    evenly spread from a random offset."""
    length: int = hi - lo + 1
    spans: int = min(MAX_SPANS, max(1, length // SPAN_EVERY))
    stride: float = length / spans
    offset: float = float(rng.uniform(0.0, max(stride - SPAN_FRAMES, 0.0)))
    return [(lo + int(k * stride + offset), min(lo + int(k * stride + offset) + SPAN_FRAMES - 1, hi)) for k in range(spans)]


def curation_path(manifest_dir: Path, name: str, segments: Sequence[str], seed: int, reach: int = 0) -> Path:
    """Where ``sampled_curation`` freezes ``name``'s curation: the segment list's digest, the seed and every rule setting are in the file
    name, so a changed rule never reuses an old file."""
    digest: str = hashlib.sha256("\n".join(segments).encode()).hexdigest()[:10]
    return manifest_dir / f"{name}-{digest}-seed{seed}-runs{SPAN_FRAMES}per{SPAN_EVERY}max{MAX_SPANS}-reach{reach}.spans.parquet"


def sampled_curation(dataset: DatasetEntry, segments: Sequence[str], path: Path, seed: int = 0, reach: int = 0) -> Path:
    """Freeze ~3 fps of every segment as short runs of consecutive frames (one run decodes from one keyframe), evenly spread with a
    seeded offset and capped per episode, so long episodes do not outweigh short ones. Reused when it already exists (name it with
    ``curation_path``).

    ``reach``: frames kept free at each segment's start, for label ``Field`` windows that read that far back (``label_fields``): the
    dataloader skips a sample whose window has no row. A segment shorter than that keeps no frame."""
    if path.exists():
        return path
    full: pa.Table = Curation.from_source(dataset.filter_segments(list(segments)), index="frame_index").to_arrow()
    table: pa.Table = curation_spans(full, segments, np.random.default_rng(seed), reach)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial: Path = path.with_suffix(f".{os.getpid()}.partial.parquet")  # two runs may freeze the same file at once
    Curation.from_arrow(dataset, table).write_parquet(partial)
    # On the NAS's NFS shares a file created over NFS can refuse later opens until its mode is set explicitly.
    os.chmod(partial, 0o644)
    os.replace(partial, path)
    return path


def curation_spans(full: pa.Table, segments: Sequence[str], rng: np.random.Generator | None, reach: int) -> pa.Table:
    """``sampled_curation``'s spans from each segment's whole ``frame_index`` range (``full``: segment_id, start, end); ``rng`` None:
    one span from the reach to the segment's end (``window_curation``). A requested segment without a range (no base layer, no frames)
    fails here instead of silently leaving training."""
    ids: list[str] = full["segment_id"].to_pylist()
    missing: list[str] = sorted(set(segments) - set(ids))
    if missing:
        raise ValueError(f"{len(missing)} requested segments have no frame_index range (no base layer?): {missing}")
    starts: list[int] = []
    ends: list[int] = []
    kept: list[str] = []
    for segment, lo, hi in zip(ids, full["start"].cast(pa.int64()).to_pylist(), full["end"].cast(pa.int64()).to_pylist(), strict=True):
        if hi < lo + reach:
            continue
        for first, last in frame_spans(lo + reach, hi, rng) if rng is not None else [(lo + reach, hi)]:
            kept.append(segment)
            starts.append(first)
            ends.append(last)
    return pa.table({"segment_id": pa.array(kept, type=full["segment_id"].type), "start": pa.array(starts, type=pa.int64()).cast(full["start"].type),
                     "end": pa.array(ends, type=pa.int64()).cast(full["end"].type)}).replace_schema_metadata(full.schema.metadata)


def productive_pass[T](outputs: Iterator[T], name: str, segments: Sequence[str], endless: bool) -> Iterator[T]:
    """One producer pass: what it yields to training, counted after label and crop rejection (the final flush included). An endless
    producer whose pass yields nothing raises: it would re-run such passes forever while the trainer waits. A finite pass may be
    empty."""
    count: int = 0
    for output in outputs:
        count += 1
        yield output
    if endless and count == 0:
        raise ValueError(f"{name}: a dataloader pass over {len(segments)} segments yielded no training sample (no frame decoded, or "
                         f"every frame lost its labels or crops): {list(segments)}")


BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()
TRANSIENT_FETCH: tuple[str, ...] = ("h2 protocol error", "error reading a body from connection", "transport error", "tcp connect error")
"""Catalog fetch failures of a live server: a dropped stream or connection. A restarted OSS catalog gives its datasets new ids, so
a producer cannot outlive a restart; these are the failures a later pass survives."""
FETCH_BACKOFF_S: tuple[float, ...] = (5.0, 15.0, 45.0, 120.0)


def retrying_passes[T](passes: Callable[[int], Iterator[T]], seeds: Iterable[int], name: str,
                       backoff: Sequence[float] = FETCH_BACKOFF_S, stop: threading.Event | None = None) -> Iterator[T]:
    """Each seed's pass in turn; a pass that fails on a transient catalog fetch (``TRANSIENT_FETCH``) is logged and given up, and after
    ``backoff[n]`` seconds the next seed's pass starts (an iterator cannot resume after it raises). Only a pass that completes resets
    the count: ``len(backoff)`` retries in a row, and the next transient failure raises; any other error raises at once. ``stop`` set
    (a closing stream): return instead of waiting or starting another pass."""
    wait: threading.Event = stop if stop is not None else threading.Event()
    failures: int = 0
    for seed in seeds:
        if wait.is_set():
            return
        try:
            yield from passes(seed)
            failures = 0
        except BeartypeException:
            raise
        except Exception as error:
            if failures >= len(backoff) or not any(message in str(error) for message in TRANSIENT_FETCH):
                raise
            print(f"{name}: catalog fetch failed in pass {seed} ({str(error).splitlines()[0][:160]}); next pass in {backoff[failures]:.0f} s "
                  f"(retry {failures + 1}/{len(backoff)})", flush=True)
            if wait.wait(backoff[failures]):
                return
            failures += 1


def load_curation(dataset: DatasetEntry, path: Path, index: str = "frame_index") -> Curation:
    """A frozen curation file (``sampled_curation``) as a ``Curation`` of ``dataset``.

    The file names the dataset id it was written for. An OSS catalog that registers the same recordings again (a restored or
    rebuilt catalog, the gate catalog) gives the dataset a new id, and ``Curation.from_parquet`` then refuses the file. If every
    segment it selects is in ``dataset`` and it is on ``index``, it is bound to ``dataset`` instead.

    Raises:
        ValueError: If the file is on another timeline, or selects segments ``dataset`` does not hold (named).
    """
    import pyarrow.parquet as pq

    table: pa.Table = pq.read_table(path)
    metadata: dict[bytes, bytes] = table.schema.metadata or {}
    if metadata.get(b"dataset_id") == str(dataset.id).encode():
        return Curation.from_parquet(dataset, path)
    if metadata.get(b"index_name") != index.encode():
        raise ValueError(f"{path}: a curation on {metadata.get(b'index_name', b'?').decode()}, not {index}")
    held: set[str] = set(dataset.segment_ids())
    if missing := sorted({str(s) for s in table["segment_id"].to_pylist()} - held):
        raise ValueError(f"{path}: {len(missing)} curated segments are not in {dataset.name}: {missing}")
    print(f"{dataset.name}: curation {path.name} was written for dataset id {metadata.get(b'dataset_id', b'?').decode()}; bound to {dataset.id}")
    return Curation.from_arrow(dataset, table.replace_schema_metadata({**metadata, b"dataset_id": str(dataset.id).encode()}))


def curated_frames(curation: Curation) -> dict[str, Int64[ndarray, "n"]]:
    """Segment -> the frame indices a curation selects."""
    table: pa.Table = curation.to_arrow()
    out: dict[str, list[int]] = {}
    for segment, lo, hi in zip(table["segment_id"].to_pylist(), table["start"].cast(pa.int64()).to_pylist(), table["end"].cast(pa.int64()).to_pylist(), strict=True):
        out.setdefault(segment, []).extend(range(lo, hi + 1))
    return {segment: np.unique(np.asarray(frames, dtype=np.int64)) for segment, frames in out.items()}


PASS_STRIDE: int = 1_000_000
"""An endless producer's pass p of epoch e shuffles with seed e * PASS_STRIDE + p."""


METRICS_EVERY_S: float = 120.0
"""Seconds between two dataloader metrics lines of a producer."""


def report_metrics(stream: RerunIterableDataset, name: str, last: float) -> float:
    """Print the dataloader's cumulative fetch / decode metrics (``metrics.summary()``) as one JSON line every ``METRICS_EVERY_S``;
    returns the time of the last line."""
    now: float = time.monotonic()
    if now - last < METRICS_EVERY_S:
        return last
    print(json.dumps({"dataloader_metrics": name, **stream.metrics.summary()}), flush=True)
    return now


NVDEC_SLICE: int = 64
"""Frames per NVDEC call: bounds the RGB peak (64 x 1080p = 400 MB) before the grey + pooled-input transform shrinks it."""
LABEL_GROUP: int = 64
"""Samples labelled together from their ``Field`` values (one row-label call per segment in the group)."""


RowLabeller = Callable[[str, LabelRows], FrameLabels]
"""A segment's labels of the frames of ``LabelRows`` (``coco133_row_labels``, ``hand_row_labels``)."""


def sample_labels(columns: Sequence[str], label: RowLabeller, keys: Sequence[tuple[str, int]], samples: Sequence[Mapping[str, object]],
                  mesh_vertices: int = 0) -> list[tuple[FrameLabels, int]]:
    """DetNet labels of dataloader samples from their label ``Field`` values (``label_fields``): per sample its segment's
    ``FrameLabels`` and the sample's row in them. ``keys``: (segment, frame_index) per sample."""

    by_segment: dict[str, list[int]] = {}
    for position, (segment, _) in enumerate(keys):
        by_segment.setdefault(segment, []).append(position)
    found: dict[int, tuple[FrameLabels, int]] = {}
    for segment, positions in by_segment.items():
        frames: list[int] = [keys[p][1] for p in positions]
        rows = rows_from_samples(frames, [samples[p] for p in positions], columns, {}, mesh_vertices=mesh_vertices)
        labels: FrameLabels = label(segment, rows)
        row_of: dict[int, int] = {int(f): r for r, f in enumerate(rows.frames.tolist())}
        for p, f in zip(positions, frames, strict=True):
            found[p] = (labels, row_of[f])
    return [found[p] for p in range(len(keys))]


@dataclass(frozen=True, slots=True)
class FieldLabels:
    """A producer's label ``Field``s (``data.label_fields``) and the per-segment statics their labels read."""

    segments: list[str]
    columns: LabelColumns | HandColumns
    fields: dict[str, Field]
    hands: dict[str, HandStatics]
    """Hand-model datasets: each segment's cameras and hand profile."""
    statics: dict[str, pa.Table]
    """2D-keypoint datasets: each segment's static camera row."""
    faces: Int64[Tensor, "f 3"] | None
    """``coco133_mesh``: the dataset's mesh topology."""


def field_labels(spec: SourceSpec, dataset: DatasetEntry, segments: list[str], keynet: bool) -> FieldLabels:
    """The label columns of ``spec``'s dataset as ``Field``s (KeyNet's with its window) and the statics of ``segments``."""
    window: tuple[int, ...] | None = keynet_window(spec.dataset) if keynet else None
    if spec.labels == "hand_model":
        hand: HandColumns = hand_columns(layout_for(spec.dataset))
        return FieldLabels(segments, hand, label_fields(hand, window), hand_statics(dataset, spec.dataset, segments, None if keynet else 0), {}, None)
    columns: LabelColumns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet)
    faces: Int64[Tensor, "f 3"] | None = None
    if spec.labels == "coco133_mesh":
        from handtrack.data.mesh_views import mesh_faces

        faces = mesh_faces(dataset, spec.dataset, segments[0])
    return FieldLabels(segments, columns, label_fields(columns, window), {}, segment_statics(dataset, segments, static_entities(spec)), faces)


def window_curation(dataset: DatasetEntry, segments: Sequence[str], reach: int) -> Curation:
    """Every frame of ``segments`` from ``reach`` on: a KeyNet stream without a sampled curation (the dataloader would decode the frames
    whose window reaches before the segment's start, then drop them)."""
    full: pa.Table = Curation.from_source(dataset.filter_segments(list(segments)), index="frame_index").to_arrow()
    return Curation.from_arrow(dataset, curation_spans(full, segments, None, reach))


def curated_segments(name: str, curation: Curation | None, segments: Sequence[str]) -> list[str]:
    """The segments a producer reads: the curation's (it drops segments shorter than its reach), else ``segments``. None left raises."""
    listed: list[str] = sorted(set(curation.to_arrow()["segment_id"].to_pylist())) if curation is not None else list(segments)
    if not listed:
        raise ValueError(f"{name}: no segment to read: the curation kept none of the {len(segments)} requested segments {list(segments)}")
    return listed


def nvdec_producer(spec: SourceSpec, segments: Sequence[str], *, dataset: DatasetEntry, device: torch.device, curation: Curation | None = None,
                   endless: bool = False, fetch_block_size: int = 1024, chunk: int = 256, stop: threading.Event | None = None) -> Producer:
    """A ``Producer`` that decodes on NVDEC in the training process.

    One ``RerunIterableDataset`` (built once, ``set_epoch`` per pass) fetches each sample's GOP window and its label columns
    (``data.label_fields``) in the same block; ``KeyedBatchNvdecDecoder`` decodes the fetched windows and turns them into DetNet's pooled
    input on the device (``detnet_pooled``). ``curation`` given: its segments, ``segments`` ignored.
    """
    fields: dict[str, Field] = {f"cam{c}": camera_field(spec, c, device) for c in range(len(spec.cameras))}
    setup: FieldLabels = field_labels(spec, dataset, curated_segments(spec.dataset, curation, segments), keynet=False)
    fields |= setup.fields
    names: list[str] = setup.columns.all()
    mesh_vertices: int = 0 if setup.faces is None else int(setup.faces.max()) + 1

    def label(segment: str, rows: LabelRows) -> FrameLabels:
        columns: LabelColumns | HandColumns = setup.columns
        if isinstance(columns, HandColumns):
            return hand_row_labels(spec, columns, rows, setup.hands[segment])
        return coco133_row_labels(spec, columns, rows, setup.statics[segment], setup.faces)

    stream = RerunIterableDataset(DataSource(dataset, None if curation is not None else list(segments), curation=curation), index="frame_index", fields=fields,
                                  fetch_block_size=fetch_block_size, shuffle_strategy=BlockShuffle(), decode_threads=len(spec.cameras))

    def produce(epoch: int) -> Iterator[DetNetSamples]:
        reported: float = time.monotonic()

        def one_pass(seed: int) -> Iterator[DetNetSamples]:
            nonlocal reported
            stream.set_epoch(seed)
            pooled: list[Tensor] = []
            rows: list[tuple[FrameLabels, int, int]] = []
            group: list[dict] = []
            for sample in itertools.chain(stream, [None]):
                if sample is not None:
                    for c in range(len(spec.cameras)):
                        if not isinstance(sample[f"cam{c}"], KeyedFrame):
                            raise TypeError(f"{spec.dataset}: camera {c} decoded to {type(sample[f'cam{c}']).__name__}, not a KeyedFrame")
                    group.append(sample)
                    if len(group) < LABEL_GROUP:
                        continue
                labels_of = sample_labels(names, label, [(item["cam0"].segment_id, item["cam0"].index) for item in group], group, mesh_vertices)
                for item, (labels, row) in zip(group, labels_of, strict=True):
                    for c in range(len(spec.cameras)):
                        if bool(labels.image_valid[row, c]):
                            pooled.append(item[f"cam{c}"].image)
                            rows.append((labels, row, c))
                group = []
                while len(pooled) >= chunk or (sample is None and pooled):
                    yield _samples(spec, pooled[:chunk], rows[:chunk], device)
                    pooled, rows = pooled[chunk:], rows[chunk:]
                    reported = report_metrics(stream, spec.dataset, reported)

        if not endless:
            yield from productive_pass(one_pass(epoch), spec.dataset, setup.segments, endless)
            return
        yield from retrying_passes(lambda seed: productive_pass(one_pass(seed), spec.dataset, setup.segments, endless),
                                   itertools.count(epoch * PASS_STRIDE), spec.dataset, stop=stop)

    return produce


def _samples(spec: SourceSpec, pooled: list[Tensor], rows: list[tuple[FrameLabels, int, int]], device: torch.device) -> DetNetSamples:
    """One chunk of device-side pooled DetNet inputs with their labels (``FrameLabels``, row, camera) gathered on the host and moved once."""
    hand_label: Int64[Tensor, "m 2"] = torch.stack([labels.hand_label[f, c] for labels, f, c in rows]).to(device)
    circles: Float32[Tensor, "m 2 3"] = torch.stack([labels.circles[f, c] for labels, f, c in rows]).to(device)
    net_xy: Float32[Tensor, "m 2 21 2"] = torch.stack([labels.net_xy[f, c] for labels, f, c in rows]).to(device)
    in_front: Bool[Tensor, "m 2 21"] = torch.stack([labels.in_front[f, c] for labels, f, c in rows]).to(device)
    truth = ImageHands(net_xy=net_xy, points_cam=torch.zeros((*net_xy.shape[:-1], 3), device=device), in_front=in_front,
                       valid=torch.ones(hand_label.shape, dtype=torch.bool, device=device))
    samples: DetNetSamples = detnet_samples(torch.stack(pooled), hand_label, circles, truth, spec.dataset_index, 0)
    camera: Int64[Tensor, "m"] = torch.tensor([spec.camera_offset + c for _, _, c in rows], device=device)
    return dataclasses.replace(samples, camera=camera)


def training_finish(augment: DetNetAugment, intensity_range: tuple[float, float] = (0.6, 1.4)):
    """``EchoStream`` finish for training: circle sanity, intensity scaling and the GPU augmentation."""

    def finish(samples: DetNetSamples, generator: torch.Generator) -> DetNetBatch:
        centre: Float32[Tensor, "b 2 2"] = samples.circle[..., :2]
        sane: Bool[Tensor, "b 2"] = (samples.circle[..., 2] <= MAX_CIRCLE_RADIUS) & (centre >= -CENTRE_MARGIN).all(-1) & (centre <= 1 + CENTRE_MARGIN).all(-1)
        pooled: Float32[Tensor, "b 1 120 160"] = scale_intensity(samples.pooled[:, None].float() / 255.0, generator, *intensity_range)
        batch = DetNetBatch(pooled=pooled, circle=samples.circle, presence=samples.presence, circle_mask=samples.circle_mask & sane,
                            presence_mask=samples.presence_mask, dataset=samples.dataset)
        return augment_detnet(batch, samples.points, samples.in_front, augment, generator) if augment.enabled else batch

    return finish


HF_SHARD: str = "property:gsi_provenance:hf_shard"


def known_shard_segments(ids: list[str], shards: list[list[str] | None], held_shards: set[str]) -> list[str]:
    """The segments with exactly one known shard that is not held out. Fails closed: a segment without shard provenance (null,
    empty, several values) could belong to a held-out scene, so it is left out."""
    return [s for s, shard in zip(ids, shards, strict=True) if shard is not None and len(shard) == 1 and shard[0] and shard[0] not in held_shards]


SESSION_COLUMNS: tuple[str, str] = ("property:episode:sst", "property:RecordingInfo:start_time")
"""Segment-table columns of a recording session: scene type and start time (ns)."""


def session_key(sst: str, start_time_ns: int) -> str:
    """A session as ``<episode:sst>@<UTC day of RecordingInfo:start_time>`` (Gen-HumanEgo episodes of one scene and day)."""
    return f"{sst}@{datetime.datetime.fromtimestamp(start_time_ns / 1e9, datetime.UTC).date()}"


def known_session_segments(ids: list[str], ssts: list | None, starts: list | None, held_sessions: set[str]) -> list[str]:
    """The segments with a known session that is not held out. Fails closed, as ``known_shard_segments``: a segment without a scene
    type or start time could belong to a held-out session."""
    return [s for s, sst, start in zip(ids, ssts or [None] * len(ids), starts or [None] * len(ids), strict=True)
            if sst and start and sst[0] and session_key(sst[0], int(start[0])) not in held_sessions]
