"""DetNet producers on the Rerun 0.44 dataloader: catalog -> CPU luma decode -> labels, in spawn workers; letterbox on the GPU.

One ``RerunIterableDataset`` per training dataset samples a frozen ``Curation`` (the segments' ``frame_index`` ranges, one field
per camera video) with a seeded ``BlockShuffle``, so each epoch's order is reproducible. Each decoded frame carries its
(segment, frame) (simplecv's ``KeyedFrame``), and the worker labels it from a per-segment table it builds once: the existing
hand-model path (``segment_labels``) for UmeTrack and SHOW3D, ``coco133_hands`` for datasets that ship 2D keypoints (GSI,
Gen-HumanEgo).
Workers letterbox and pool too, so only 160x120 samples reach the training process.
"""

import dataclasses
import hashlib
import itertools
import json
import os
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing import resource_tracker
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import rerun as rr
import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.experimental.dataloader import BlockShuffle, DataSource, Field, RerunIterableDataset, Yuv420Frame
from rerun.experimental.spans import Curation
from simplecv.catalog_video_codec import CatalogCodecName
from simplecv.rerun_dataloader import KeyedFrame, KeyedVideoFrameDecoder
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from handtrack.data.augment import DetNetAugment, augment_detnet
from handtrack.data.batches import DetNetBatch
from handtrack.data.cache import CENTRE_MARGIN, MAX_CIRCLE_RADIUS
from handtrack.data.catalog import (
    UPRIGHT_TURNS,
    hand_timeline,
    layout_for,
    read_rig,
    read_statics,
    read_timeline_table,
    segment_infos,
    segment_table,
    timeline_frames,
)
from handtrack.data.echo import Producer
from handtrack.data.label_fields import LabelColumns, LabelRows
from handtrack.data.luma import grey_from_luma, grey_from_rgb
from handtrack.data.segment_labels import segment_labels
from handtrack.data.stream import DetNetSamples, ImageHands, detnet_samples
from handtrack.geometry.letterbox import Letterbox, letterbox_for
from handtrack.labels.coco2d import coco133_hands
from handtrack.labels.crops import scale_intensity

LabelKind = Literal["hand_model", "coco133", "coco133_mesh"]
"""coco133_mesh: coco133 plus the hand meshes (``data.mesh_views``): mesh trust, mesh circles and hand-on-hand visibility."""
SHARING_STRATEGY: str = "file_system"
"""Tensors from workers travel as named shared-memory files: the default file-descriptor strategy opens an authenticated socket
per tensor in the training process, and those handshakes starved the training loop."""
WORKER_NICENESS: int = 10
RESERVED_CORES: int = 4
"""The first cores stay free of decode workers, for the training process's threads (kernel launches, producers)."""
"""Decode workers run at this niceness so the training process preempts them."""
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
    quarter_turns: tuple[int, ...] | None = None
    """Clockwise quarter turns per camera before the letterbox (``catalog.UPRIGHT_TURNS``); None: the legacy letterbox."""


DATASET_SPECS: dict[str, tuple[tuple[str, ...], CatalogCodecName, LabelKind, int, float | None]] = {
    "dataforge-umetrack": (tuple(f"/world/rig_00/cam_0{i}" for i in range(4)), "av1", "hand_model", 0, None),
    "dataforge-show3d": (("/world/rig_01/cam_00", "/world/rig_01/cam_01"), "av1", "hand_model", 4, None),
    "gsi-six-view": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "hevc", "coco133", 8, None),
    "dataforge-gen-humanego-subset": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "h264", "coco133", 14, 0.8),
    "dataforge-hot3d-quest3": (("/world/rig_00/cam_00", "/world/rig_00/cam_01"), "av1", "hand_model", 6, None),
    "dataforge-hocap": (tuple(f"/world/rig_0{i}/cam_00" for i in range(8)), "av1", "coco133", 32, None),
    "dataforge-gsi-robocap": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "hevc", "coco133", 20, None),
    "dataforge-gen-humanego": (tuple(f"/world/rig_00/cam_0{i}" for i in range(6)), "h264", "coco133_mesh", 26, 0.8),
}
"""Datasets the producers read: cameras, codec, label path, first unique camera id, and the coco133 trust score.
HOT3D is evaluation only (its catalog split has no training segments)."""


def source_spec(dataset: str, dataset_index: int, upright: bool = False) -> SourceSpec:
    """``upright``: turn every camera upright (``UPRIGHT_TURNS``), frames and labels alike."""
    cameras, codec, labels, camera_offset, min_score = DATASET_SPECS[dataset]
    return SourceSpec(dataset, dataset_index, cameras, codec, labels, camera_offset, min_score, UPRIGHT_TURNS[dataset] if upright else None)


def camera_letterbox(spec: SourceSpec, camera: int, width: int, height: int) -> Letterbox:
    return letterbox_for(width, height, None if spec.quarter_turns is None else spec.quarter_turns[camera])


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


def hand_model_labels(dataset, name: str, segment: str, infos: dict, quarter_turns: tuple[int, ...] | None = None) -> FrameLabels:
    """UmeTrack / SHOW3D: the existing ground-truth labels (hand model forward kinematics, our lens models), without meshes; indexed by
    the ``frame_index`` of the label rows."""
    info = infos[segment]
    layout = layout_for(name)
    statics: pa.Table = read_statics(dataset, info)
    rig, letterboxes = read_rig(statics, info, quarter_turns)
    table: pa.Table = read_timeline_table(dataset, info)
    timeline = hand_timeline(table, statics, info)
    frames, rows = timeline_frames(table)
    labels = segment_labels(timeline, rig, letterboxes, rows, layout.pose_gated, mesh_labels=False)
    out = _empty_labels(int(frames.max()) + 1 if len(frames) else 0, len(letterboxes))
    at: Tensor = torch.from_numpy(frames)
    out.image_valid[at] = labels.image_valid
    out.hand_label[at] = labels.hand_label
    out.circles[at] = labels.circles
    out.net_xy[at] = labels.projection.net_xy
    out.in_front[at] = labels.projection.in_front
    return out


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


def coco133_labels(dataset, spec: SourceSpec, segment: str, frames: Int64[ndarray, "n"] | None = None) -> FrameLabels:
    """GSI / Gen-HumanEgo labels of one segment from its own queries (evaluation; training reads the same columns as dataloader
    ``Field``s, ``data.label_fields``), indexed by ``frame_index``. ``frames``: label only these. See ``coco133_row_labels``."""
    if spec.dataset == "dataforge-hocap":  # its own keypoint entity and MANO-fit trust (data.hocap)
        from handtrack.data.hocap import hocap_labels

        return hocap_labels(dataset, spec, segment)
    from handtrack.data.label_fields import label_columns, rows_from_table

    columns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet=False)
    statics: pa.Table = dataset.filter_segments([segment]).filter_contents(static_entities(spec)).reader(index=None).to_arrow_table()
    names: list[str] = columns.all()
    rows = rows_from_table(frame_rows(dataset, segment, sorted({n.split(":")[0] for n in names}), frames), names)
    faces: Int64[Tensor, "f 3"] | None = None
    if spec.labels == "coco133_mesh":
        from handtrack.data.mesh_views import mesh_faces

        faces = mesh_faces(dataset, spec.dataset, segment)
    labels: FrameLabels = coco133_row_labels(spec, columns, rows, statics, faces)
    out = _empty_labels(int(rows.frames.max()) + 1 if len(rows.frames) else 0, len(spec.cameras))
    at: Tensor = torch.from_numpy(rows.frames)
    for f in dataclasses.fields(FrameLabels):
        getattr(out, f.name)[at] = getattr(labels, f.name)
    return out


def static_entities(spec: SourceSpec) -> list[str]:
    """The per-segment static entities the labels read: each camera's lens and resolution, and for mesh or KeyNet labels its pose."""
    return [*spec.cameras, *(f"{c}/pinhole" for c in spec.cameras)]


def coco133_row_labels(spec: SourceSpec, columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"] | None) -> FrameLabels:
    """Labels of the k frames of ``rows`` (``label_fields.LabelRows``, one segment): the stored lens-aware ``coco133_uv_projected``
    keypoints and the per-hand trust columns; with ``coco133_mesh`` also the hand meshes (``data.mesh_views``): a hand is trusted only
    with a finite mesh and a rig pose, its circle encloses the mesh, and keypoints behind the other hand do not count."""
    from handtrack.data.label_fields import hand_trust

    count: int = len(rows.frames)
    trusted: Bool[ndarray, "f 2"] = hand_trust(rows, columns, spec.min_score)
    resolutions: list[list[float]] = [statics[f"{camera}/pinhole:Pinhole:resolution"][0].as_py()[0] for camera in spec.cameras]
    letterboxes: list[Letterbox] = [camera_letterbox(spec, c, int(w), int(h)) for c, (w, h) in enumerate(resolutions)]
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
        hands = coco133_hands(torch.from_numpy(uv), torch.from_numpy(weight), torch.from_numpy(trusted), letterboxes[c],
                              hidden=None if hidden is None else hidden[:, c])
        out.image_valid[:, c] = hands.image_valid
        out.hand_label[:, c] = hands.hand_label
        out.circles[:, c] = hands.circles if circles is None else circles[:, c]
        out.net_xy[:, c] = hands.net_xy
        out.in_front[:, c] = hands.in_front
    return out


def _mesh_labels(spec: SourceSpec, columns: LabelColumns, rows: LabelRows, statics: pa.Table, faces: Int64[Tensor, "f 3"]
                 ) -> tuple[Bool[Tensor, "f c 2 21"], Float32[Tensor, "f c 2 3"], Bool[Tensor, "f 2"]]:
    """The mesh part of ``coco133_row_labels``: hidden keypoints, mesh circles in the net frame and per-hand mesh trust (mesh and rig pose)."""
    from handtrack.data.catalog import _generic_model
    from handtrack.data.keynet_rerun import coco3d_rig, coco_landmarks, palm_coefficients
    from handtrack.data.label_fields import mesh_rows, world_from_rig
    from handtrack.data.mesh_views import hidden_by_other_hand, mesh_circles, to_cameras

    rig, _ = coco3d_rig(statics, spec.cameras, spec.dataset)
    pose: Float32[Tensor, "f 4 4"] = torch.from_numpy(world_from_rig(rows, columns))
    posed: Bool[Tensor, "f"] = torch.isfinite(pose).all(dim=-1).all(dim=-1)
    stacked, finite = mesh_rows(rows, columns)
    vertices: Float32[Tensor, "f 2 v 3"] = torch.from_numpy(stacked)
    has_mesh: Bool[Tensor, "f 2"] = torch.from_numpy(finite)
    xyz, xyz_weight = columns.world()
    weight: Float32[ndarray, "f 133"] = np.where((rows.has(xyz) & rows.has(xyz_weight))[:, None], rows.values(xyz_weight), np.float32(0.0))
    points, _ = coco_landmarks(torch.from_numpy(rows.values(xyz)), torch.from_numpy(weight), palm_coefficients(_generic_model().landmark_rest_positions.float()))
    vertices_cam: Float32[Tensor, "f c 2 v 3"] = to_cameras(rig, pose, vertices)
    hidden: Bool[Tensor, "f c 2 21"] = hidden_by_other_hand(to_cameras(rig, pose, points), vertices_cam, faces)
    sizes: list[tuple[int, int]] = [(int(w), int(h)) for w, h in rig.image_size.tolist()]
    circles: Float32[Tensor, "f c 2 3"] = mesh_circles(rig, vertices_cam, [camera_letterbox(spec, c, w, h) for c, (w, h) in enumerate(sizes)])
    return hidden, circles, has_mesh & posed[:, None]


class LabelledFrames(IterableDataset):
    """Runs in a spawn worker: samples this worker's shard of the curation and yields ready ``DetNetSamples`` chunks (CPU tensors).

    The worker also letterboxes and pools each image, so only 160x120 bytes cross the process boundary and the training
    process does no per-image work (its Python threads would otherwise starve the training loop of the interpreter lock).
    """

    def __init__(self, spec: SourceSpec, segments: Sequence[str], curation_path: str, epoch: int, catalog_url: str, chunk: int = 256) -> None:
        self.spec, self.segments, self.curation_path, self.epoch, self.catalog_url, self.chunk = spec, list(segments), curation_path, epoch, catalog_url, chunk

    def __iter__(self) -> Iterator[DetNetSamples]:
        torch.set_num_threads(1)
        # The file_system strategy starts torch_shm_manager from this worker. It must not inherit the multiprocessing resource
        # tracker's pipe: the tracker exits only when every copy closes, the manager waits for the training process to disconnect,
        # and the training process waits for the tracker at exit, so the interpreter never exits.
        tracker_fd: int | None = getattr(resource_tracker._resource_tracker, "_fd", None)  # private, absent from the stubs
        if tracker_fd is not None:
            os.set_inheritable(tracker_fd, False)
        torch.multiprocessing.set_sharing_strategy(SHARING_STRATEGY)
        # Decode workers fill every core; the training process must still get CPU at once to keep the GPU fed.
        os.nice(WORKER_NICENESS)
        cores: set[int] = os.sched_getaffinity(0)
        if len(cores) > RESERVED_CORES:
            os.sched_setaffinity(0, sorted(cores)[RESERVED_CORES:])
        dataset = rr.catalog.CatalogClient(self.catalog_url).get_dataset(self.spec.dataset)
        curation = Curation.from_parquet(dataset, self.curation_path)
        fields = {f"cam{c}": Field(_video_field(camera), decode=KeyedVideoFrameDecoder(codec=self.spec.codec, output_format="yuv420p"))
                  for c, camera in enumerate(self.spec.cameras)}
        # The dataset shards itself across this DataLoader's workers. Samples a camera lacks are skipped without a limit, because a
        # camera can lack video for long stretches; rerun_producer fails a pass that yields nothing.
        stream = RerunIterableDataset(DataSource(dataset, self.segments, curation=curation), curation.index_name, fields, shuffle_strategy=BlockShuffle(),
                                      seed=self.epoch, max_consecutive_skipped_samples=None)
        infos: dict = {i.segment_id: i for i in segment_infos(self.spec.dataset, segment_table(dataset))} if self.spec.labels == "hand_model" else {}
        cache: dict[str, FrameLabels] = {}
        pending: list[DetNetSamples] = []
        for sample in stream:
            keyed: list[KeyedFrame[Yuv420Frame]] = []
            for c in range(len(self.spec.cameras)):
                value = sample[f"cam{c}"]
                if not isinstance(value, KeyedFrame):
                    raise TypeError(f"{self.spec.dataset}: camera {c} decoded to {type(value).__name__}, not a KeyedFrame")
                keyed.append(value)
            segment: str = keyed[0].segment_id
            frame: int = keyed[0].index
            labels = cache.get(segment)
            if labels is None:
                cache.clear()  # BlockShuffle keeps a worker on one segment for a block; one segment's labels at a time bounds memory
                labels = hand_model_labels(dataset, self.spec.dataset, segment, infos, self.spec.quarter_turns) if self.spec.labels == "hand_model" else coco133_labels(dataset, self.spec, segment)
                cache[segment] = labels
            if frame >= labels.image_valid.shape[0]:
                continue
            for c, camera_frame in enumerate(keyed):
                if not bool(labels.image_valid[frame, c]):
                    continue
                video: Yuv420Frame = camera_frame.image
                full: Bool[Tensor, "1"] = torch.tensor([str(video.color_range).lower().endswith("full")])
                grey: UInt8[Tensor, "1 h w"] = grey_from_luma(video.y[:, 0] if video.y.dim() == 4 else video.y, full)
                net: UInt8[Tensor, "1 480 640"] = camera_letterbox(self.spec, c, int(grey.shape[-1]), int(grey.shape[-2])).apply(grey)
                hand_label: Int64[Tensor, "1 2"] = labels.hand_label[frame, c][None]
                truth = ImageHands(net_xy=labels.net_xy[frame, c][None], points_cam=torch.zeros((1, 2, 21, 3)), in_front=labels.in_front[frame, c][None],
                                   valid=torch.ones((1, 2), dtype=torch.bool))
                pending.append(detnet_samples(net, hand_label, labels.circles[frame, c][None], truth, self.spec.dataset_index, self.spec.camera_offset + c))
                if len(pending) == self.chunk:
                    yield _concat(pending)
                    pending = []
        if pending:
            yield _concat(pending)


def _concat(parts: list[DetNetSamples]) -> DetNetSamples:
    return DetNetSamples(**{f.name: torch.cat([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(DetNetSamples)})


def build_curation(spec: SourceSpec, segments: Sequence[str], catalog_url: str, path: Path) -> Path:
    """Freeze the segments' ``frame_index`` ranges into a parquet curation (each epoch shuffles its samples). Reused when it already exists.

    The ranges include frames where a camera has no video; ``LabelledFrames`` skips those while sampling."""
    if path.exists():
        return path
    dataset = rr.catalog.CatalogClient(catalog_url).get_dataset(spec.dataset)
    curation = Curation.from_source(dataset.filter_segments(list(segments)), index="frame_index")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial: Path = path.with_suffix(f".{os.getpid()}.partial.parquet")  # two runs may freeze the same file at once
    curation.write_parquet(partial)
    # On the NAS's NFS shares a file created over NFS can refuse later opens until its mode is set explicitly.
    os.chmod(partial, 0o644)
    os.replace(partial, path)
    return path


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
    rng: np.random.Generator = np.random.default_rng(seed)
    ids: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for segment, lo, hi in zip(full["segment_id"].to_pylist(), full["start"].cast(pa.int64()).to_pylist(), full["end"].cast(pa.int64()).to_pylist(), strict=True):
        if hi < lo + reach:
            continue
        for first, last in frame_spans(lo + reach, hi, rng):
            ids.append(segment)
            starts.append(first)
            ends.append(last)
    table: pa.Table = pa.table({"segment_id": pa.array(ids, type=full["segment_id"].type), "start": pa.array(starts, type=pa.int64()).cast(full["start"].type),
                                "end": pa.array(ends, type=pa.int64()).cast(full["end"].type)}).replace_schema_metadata(full.schema.metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial: Path = path.with_suffix(f".{os.getpid()}.partial.parquet")  # two runs may freeze the same file at once
    Curation.from_arrow(dataset, table).write_parquet(partial)
    # On the NAS's NFS shares a file created over NFS can refuse later opens until its mode is set explicitly.
    os.chmod(partial, 0o644)
    os.replace(partial, path)
    return path


def curated_frames(curation: Curation) -> dict[str, Int64[ndarray, "n"]]:
    """Segment -> the frame indices a curation selects."""
    table: pa.Table = curation.to_arrow()
    out: dict[str, list[int]] = {}
    for segment, lo, hi in zip(table["segment_id"].to_pylist(), table["start"].cast(pa.int64()).to_pylist(), table["end"].cast(pa.int64()).to_pylist(), strict=True):
        out.setdefault(segment, []).extend(range(lo, hi + 1))
    return {segment: np.unique(np.asarray(frames, dtype=np.int64)) for segment, frames in out.items()}


LABEL_CACHE: int = 16
"""Segments whose labels a producer keeps: a fetch block of a sparse curation spans several segments."""


PASS_STRIDE: int = 1_000_000
"""An endless producer's pass p of epoch e shuffles with seed e * PASS_STRIDE + p."""


def rerun_producer(spec: SourceSpec, segments: Sequence[str], *, catalog_url: str, curation_path: Path, workers: int, device: torch.device,
                   endless: bool = False) -> Producer:
    """A ``Producer`` for ``EchoStream``: spawn workers stream ready samples (decoded, labelled, letterboxed, pooled).
    ``endless``: after one pass over the curation start the next (a new shuffle), for ``EchoStream(epoch_steps=...)``.

    Raises:
        RuntimeError: a whole pass yields no samples (e.g. a camera has no video in any of the segments), which an endless
            producer would otherwise repeat forever.
    """

    def produce(epoch: int) -> Iterator[DetNetSamples]:
        for seed in itertools.count(epoch * PASS_STRIDE) if endless else (epoch,):
            torch.multiprocessing.set_sharing_strategy(SHARING_STRATEGY)
            loader = DataLoader(LabelledFrames(spec, segments, str(curation_path), seed, catalog_url), batch_size=None, num_workers=workers,
                                multiprocessing_context="spawn", pin_memory=False, prefetch_factor=4, persistent_workers=False)
            yielded: bool = False
            for samples in loader:
                yielded = True
                yield samples
            if not yielded:
                raise RuntimeError(f"{spec.dataset}: a pass over {len(segments)} segments yielded no samples")

    return produce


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
"""Frames per NVDEC call: bounds the RGB peak (64 x 1080p = 400 MB) before the luma + letterbox transform shrinks it."""
LABEL_GROUP: int = 64
"""Samples labelled together from their ``Field`` values (one ``coco133_row_labels`` call per segment in the group)."""


def fields_labelled(spec: SourceSpec) -> bool:
    """Whether ``spec``'s labels come as dataloader ``Field``s (``data.label_fields``); hand-model datasets and HO-Cap read theirs per
    segment."""
    return spec.labels in ("coco133", "coco133_mesh") and spec.dataset != "dataforge-hocap"


def coco133_sample_labels(spec: SourceSpec, columns: LabelColumns, statics: dict[str, pa.Table], faces: Int64[Tensor, "f 3"] | None, keys: Sequence[tuple[str, int]],
                          samples: Sequence[Mapping[str, object]]) -> list[tuple[FrameLabels, int]]:
    """DetNet labels of dataloader samples from their label ``Field`` values (``label_fields``): per sample its segment's
    ``FrameLabels`` and the sample's row in them. ``keys``: (segment, frame_index) per sample; ``statics``: per segment."""
    from handtrack.data.label_fields import rows_from_samples

    by_segment: dict[str, list[int]] = {}
    for position, (segment, _) in enumerate(keys):
        by_segment.setdefault(segment, []).append(position)
    found: dict[int, tuple[FrameLabels, int]] = {}
    for segment, positions in by_segment.items():
        frames: list[int] = [keys[p][1] for p in positions]
        rows = rows_from_samples(frames, [samples[p] for p in positions], columns.all(), {}, mesh_vertices=0 if faces is None else int(faces.max()) + 1)
        labels: FrameLabels = coco133_row_labels(spec, columns, rows, statics[segment], faces)
        row_of: dict[int, int] = {int(f): r for r, f in enumerate(rows.frames.tolist())}
        for p, f in zip(positions, frames, strict=True):
            found[p] = (labels, row_of[f])
    return [found[p] for p in range(len(keys))]


def curated_segments(curation: Curation | None, segments: Sequence[str]) -> list[str]:
    return sorted(set(curation.to_arrow()["segment_id"].to_pylist())) if curation is not None else list(segments)


def nvdec_producer(spec: SourceSpec, segments: Sequence[str], *, dataset: DatasetEntry, device: torch.device, curation: Curation | None = None,
                   endless: bool = False, fetch_block_size: int = 1024, chunk: int = 256) -> Producer:
    """A ``Producer`` that decodes on NVDEC in the training process.

    One ``RerunIterableDataset`` (built once, ``set_epoch`` per pass) fetches each sample's GOP window and, for the 2D-keypoint
    datasets, its label columns (``data.label_fields``) in the same block; ``KeyedBatchNvdecDecoder`` decodes the fetched windows, turns
    them to luma and letterboxes them on the device. Hand-model datasets and HO-Cap still read their labels once per segment.
    ``curation`` given: its segments, ``segments`` ignored.
    """
    from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder

    from handtrack.data.label_fields import label_columns, label_fields, segment_statics

    def to_net(camera: int):
        def transform(frames: UInt8[Tensor, "n 3 h w"]) -> UInt8[Tensor, "n 480 640"]:
            return camera_letterbox(spec, camera, int(frames.shape[-1]), int(frames.shape[-2])).apply(grey_from_rgb(frames))

        return transform

    fields: dict[str, Field] = {f"cam{c}": Field(_video_field(camera), decode=KeyedBatchNvdecDecoder(spec.codec, device, max_frames_per_call=NVDEC_SLICE, transform=to_net(c)))
                                for c, camera in enumerate(spec.cameras)}
    listed: list[str] = curated_segments(curation, segments)
    labelled: bool = fields_labelled(spec)
    if labelled:
        columns = label_columns(dataset, spec.cameras, spec.labels, spec.min_score, keynet=False)
        fields |= label_fields(columns, keynet=False)
        statics: dict[str, pa.Table] = segment_statics(dataset, listed, static_entities(spec))
        faces: Int64[Tensor, "f 3"] | None = None
        if spec.labels == "coco133_mesh":
            from handtrack.data.mesh_views import mesh_faces

            faces = mesh_faces(dataset, spec.dataset, listed[0])
    stream = RerunIterableDataset(DataSource(dataset, None if curation is not None else list(segments), curation=curation), index="frame_index", fields=fields,
                                  fetch_block_size=fetch_block_size, shuffle_strategy=BlockShuffle(), decode_threads=len(spec.cameras))
    infos: dict = {i.segment_id: i for i in segment_infos(spec.dataset, segment_table(dataset))} if spec.labels == "hand_model" else {}

    cache: OrderedDict[str, FrameLabels] = OrderedDict()

    def segment_labels_of(segment: str) -> FrameLabels:
        labels = cache.get(segment)
        if labels is None:
            while len(cache) >= LABEL_CACHE:
                cache.popitem(last=False)
            labels = (hand_model_labels(dataset, spec.dataset, segment, infos, spec.quarter_turns) if spec.labels == "hand_model"
                      else coco133_labels(dataset, spec, segment))
            cache[segment] = labels
        cache.move_to_end(segment)
        return labels

    def produce(epoch: int) -> Iterator[DetNetSamples]:
        reported: float = time.monotonic()
        for seed in itertools.count(epoch * PASS_STRIDE) if endless else (epoch,):
            stream.set_epoch(seed)
            nets: list[Tensor] = []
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
                if labelled:
                    labels_of = coco133_sample_labels(spec, columns, statics, faces, [(item["cam0"].segment_id, item["cam0"].index) for item in group], group)
                else:
                    labels_of = []
                    for item in group:
                        labels = segment_labels_of(item["cam0"].segment_id)
                        labels_of.append((labels, item["cam0"].index if item["cam0"].index < labels.image_valid.shape[0] else -1))
                for item, (labels, row) in zip(group, labels_of, strict=True):
                    for c in range(len(spec.cameras)):
                        if row >= 0 and bool(labels.image_valid[row, c]):
                            nets.append(item[f"cam{c}"].image)
                            rows.append((labels, row, c))
                group = []
                while len(nets) >= chunk or (sample is None and nets):
                    yield _samples(spec, nets[:chunk], rows[:chunk], device)
                    nets, rows = nets[chunk:], rows[chunk:]
                    reported = report_metrics(stream, spec.dataset, reported)

    return produce


def _samples(spec: SourceSpec, nets: list[Tensor], rows: list[tuple[FrameLabels, int, int]], device: torch.device) -> DetNetSamples:
    """One chunk of device-side net frames with their labels (``FrameLabels``, row, camera) gathered on the host and moved once."""
    hand_label: Int64[Tensor, "m 2"] = torch.stack([labels.hand_label[f, c] for labels, f, c in rows]).to(device)
    circles: Float32[Tensor, "m 2 3"] = torch.stack([labels.circles[f, c] for labels, f, c in rows]).to(device)
    net_xy: Float32[Tensor, "m 2 21 2"] = torch.stack([labels.net_xy[f, c] for labels, f, c in rows]).to(device)
    in_front: Bool[Tensor, "m 2 21"] = torch.stack([labels.in_front[f, c] for labels, f, c in rows]).to(device)
    truth = ImageHands(net_xy=net_xy, points_cam=torch.zeros((*net_xy.shape[:-1], 3), device=device), in_front=in_front,
                       valid=torch.ones(hand_label.shape, dtype=torch.bool, device=device))
    samples: DetNetSamples = detnet_samples(torch.stack(nets), hand_label, circles, truth, spec.dataset_index, 0)
    camera: Int64[Tensor, "m"] = torch.tensor([spec.camera_offset + c for _, _, c in rows], device=device)
    return dataclasses.replace(samples, camera=camera)


def training_finish(augment: DetNetAugment, intensity_range: tuple[float, float] = (0.6, 1.4)):
    """``EchoStream`` finish for training: circle sanity, intensity scaling and the GPU augmentation, as the cache path did."""

    def finish(samples: DetNetSamples, generator: torch.Generator) -> DetNetBatch:
        centre: Float32[Tensor, "b 2 2"] = samples.circle[..., :2]
        sane: Bool[Tensor, "b 2"] = (samples.circle[..., 2] <= MAX_CIRCLE_RADIUS) & (centre >= -CENTRE_MARGIN).all(-1) & (centre <= 1 + CENTRE_MARGIN).all(-1)
        pooled: Float32[Tensor, "b 1 120 160"] = scale_intensity(samples.pooled[:, None].float() / 255.0, generator, *intensity_range)
        batch = DetNetBatch(pooled=pooled, circle=samples.circle, presence=samples.presence, circle_mask=samples.circle_mask & sane,
                            presence_mask=samples.presence_mask, dataset=samples.dataset)
        return augment_detnet(batch, samples.points, samples.in_front, augment, generator) if augment.enabled else batch

    return finish
