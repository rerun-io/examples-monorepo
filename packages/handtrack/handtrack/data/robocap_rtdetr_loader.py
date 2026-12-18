"""RoboCap-10k, one explicit segment selection per official Rerun dataloader."""

import itertools
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from json import JSONDecodeError
from pathlib import Path
from typing import Literal, TypeAlias, cast

import numpy as np
import pyarrow as pa
import torch
import torch.multiprocessing
from jaxtyping import Float32, Int64, UInt8
from numpy import ndarray
from rerun.catalog import CatalogClient, DatasetEntry
from rerun.experimental.dataloader import BlockShuffle, DataSource, Field, NoShuffle, NumericDecoder, RerunIterableDataset, VideoFrameDecoder
from rerun.experimental.spans import Curation
from serde import SerdeError, serde
from serde.json import from_json
from simplecv.ops.gpu_image import pil_resize
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from handtrack.data.detector_boxes import robocap_frame_targets
from handtrack.models.egohand_rtdetr import INPUT_SIZE

CAMERAS = ("left_front", "right_front", "left_eye", "right_eye")
VideoDevice: TypeAlias = Literal["cuda", "cpu"]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Segment:
    """Per-episode metadata from the subset builder."""

    hf_shard: str
    """Scene shard used to separate the splits."""
    duration_s: float
    """Source recording duration."""
    layer_bytes: dict[str, int]
    """Size of each selected recording layer."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Manifest:
    """Frozen subsets, with optional download inventory from the subset builder."""

    train_segments: list[str]
    """Only these episodes may supply optimizer batches."""
    held_out_segments: list[str]
    """Only these episodes may supply validation and final scoring."""
    train_shards: list[str] = field(default_factory=list)
    """Shards assigned to training."""
    held_out_shards: list[str] = field(default_factory=list)
    """Shards reserved for evaluation."""
    segments: dict[str, Segment] = field(default_factory=dict)
    """Subset builder's episode inventory."""
    seed: int | None = None
    """Episode selection seed, independent of training."""
    target_bytes: int | None = None
    """Requested subset size."""
    total_bytes: int | None = None
    """Selected subset size."""
    layer_bytes: dict[str, int] = field(default_factory=dict)
    """Total bytes by layer."""
    eligible_count: int | None = None
    """Population size before sampling."""

    def __post_init__(self) -> None:
        for ids, shards in ((self.train_segments, self.train_shards), (self.held_out_segments, self.held_out_shards)):
            if not ids or len(set(ids)) != len(ids) or not all(name.strip() for name in ids):
                raise ValueError("Expected nonempty, unique episode IDs")
            if self.segments and (set(ids) - self.segments.keys() or {self.segments[name].hf_shard for name in ids} != set(shards)):
                raise ValueError("Episode inventory and shard selection disagree")
        if set(self.train_segments).intersection(self.held_out_segments) or set(self.train_shards).intersection(self.held_out_shards):
            raise ValueError("Training and held-out episodes or shards overlap")


def read_manifest(path: Path) -> Manifest:
    """Reject leakage before opening the catalog."""
    try:
        return from_json(Manifest, path.read_text())
    except (SerdeError, JSONDecodeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def eval_frames(bounds: dict[str, tuple[int, int]], exclude: dict[str, list[int]], runs: int, run_length: int, seed: int) -> dict[str, list[int]]:
    """Per episode (``bounds``: first and last ``frame_index``), ``runs`` runs of ``run_length`` consecutive frames, one at a seeded offset in
    each of ``runs`` equal stretches of the episode (spread over its length; runs decode one GOP per camera), never on an ``exclude`` frame
    (the training validation's frames, so model selection never saw them). A stretch without room for a clean run gives none."""
    rng: np.random.Generator = np.random.default_rng(seed)
    out: dict[str, list[int]] = {}
    for segment in sorted(bounds):
        first, last = bounds[segment]
        first = max(first, 0)
        banned: set[int] = set(exclude.get(segment, []))
        edges: Int64[ndarray, "r1"] = np.linspace(first, last + 1, runs + 1).astype(np.int64)
        frames: list[int] = []
        for low, high in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True):
            starts: list[int] = [s for s in range(low, high - run_length + 1) if not banned & set(range(s, s + run_length))]
            if starts:
                start: int = starts[int(rng.integers(len(starts)))]
                frames.extend(range(start, start + run_length))
        if frames:
            out[segment] = frames
    return out


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class LoaderSettings:
    """A batch counts camera images. A fetch block counts four-camera frames."""

    fetch_block_size: int = 512
    """Frames per catalog request block."""
    num_workers: int = 2
    """Spawned workers, or zero for in-process decoding."""
    batch_size: int = 32
    """Camera images per optimizer step."""
    shuffle_pool: int = 512
    """Resized images per worker to mix across nearby frames."""
    seed: int = 0
    """Base seed for frame and camera shuffling."""
    video_device: VideoDevice = "cuda"
    """TorchCodec decode device."""
    prefetch_factor: int = 2
    """Batches prefetched by each worker."""
    transfer_to_cpu: bool = True
    """Avoid CUDA IPC by returning resized batches in host memory."""

    def __post_init__(self) -> None:
        if min(self.fetch_block_size, self.batch_size, self.prefetch_factor) < 1 or min(self.num_workers, self.shuffle_pool, self.seed) < 0:
            raise ValueError("Invalid worker, fetch, shuffle, seed or batch setting")


@dataclass(frozen=True, slots=True)
class DetectorImages:
    """A batch of camera images and fixed left/right targets."""

    images: UInt8[Tensor, "m 3 h w"]
    """RGB before augmentation."""
    targets: Float32[Tensor, "m 2 4"]
    """Normalized cxcywh, NaN for absent hands."""
    visible: Int64[Tensor, "m 2"]
    """Visible COCO points per hand."""
    camera: Int64[Tensor, " m"]
    """Index in CAMERAS."""
    keys: list[tuple[str, int]] = field(default_factory=list)
    """Held-out episode and frame per image."""
    fetch_time_s: float = 0.0
    """Worker fetch stalls since its last batch."""
    decode_time_s: float = 0.0
    """Worker decode time since its last batch."""

    def to(self, device: torch.device) -> "DetectorImages":
        """Keep the provenance on the host."""
        return DetectorImages(self.images.to(device), self.targets.to(device), self.visible.to(device), self.camera, self.keys,
                              self.fetch_time_s, self.decode_time_s)


def frame_images(sample: dict[str, Tensor]) -> DetectorImages | None:
    """Decode flattened numeric fields and resize trusted views together on the video device."""
    views: list[UInt8[Tensor, "3 h w"]] = [sample[f"video{i}"] for i in range(4)]
    height, width = views[0].shape[-2:]
    uv: Float32[Tensor, "4 133 2"] = torch.stack([sample[f"uv{i}"].reshape(133, 2) for i in range(4)]).float()
    targets, visible, valid = robocap_frame_targets(uv, float(sample["left"].item()), float(sample["right"].item()), width, height)
    if not valid.all():
        return None
    resized: UInt8[Tensor, "4 3 640 640"] = pil_resize(torch.stack(views).float(), (INPUT_SIZE, INPUT_SIZE), "bilinear").to(torch.uint8)
    return DetectorImages(resized, targets, visible, torch.arange(4))


def _dataset(entry: DatasetEntry, segments: list[str], settings: LoaderSettings, curation: Curation | None = None) -> RerunIterableDataset:
    if not segments:
        raise ValueError("Explicit segment IDs are required")
    fields: dict[str, Field] = {}
    for index, camera in enumerate(CAMERAS):
        decoder = VideoFrameDecoder(codec="h265", backend="torchcodec", device=settings.video_device)
        fields[f"video{index}"] = Field(f"/camera/{camera}/image:VideoStream:sample", decode=decoder)
        fields[f"uv{index}"] = Field(f"/world/rig_00/cam_{index:02}/pinhole/coco133_uv_projected:Points2D:positions", decode=NumericDecoder())
    for side in ("left", "right"):
        fields[side] = Field(f"/world/gt/hands/{side}/confidence:Scalars:scalars", decode=NumericDecoder())
    return RerunIterableDataset(
        source=DataSource(dataset=entry, segments=segments, curation=curation),
        index="frame", fields=fields, seed=settings.seed,
        # Sparse evaluation runs may decode up to a GOP of preroll per selected frame.
        fetch_block_size=settings.fetch_block_size if curation is None else min(16, settings.fetch_block_size),
        shuffle_strategy=BlockShuffle() if curation is None else NoShuffle(),
        # Missing values would silently shift the held-out frame IDs.
        max_consecutive_skipped_samples=0,
    )


def _worker_times(dataset: RerunIterableDataset) -> tuple[int, int]:
    """Read the two nanosecond counters behind DataLoaderMetrics.summary().fetch_wait_fraction.

    Rerun 0.46 only exposes cumulative ratios in the parent. A difference of ratios
    cannot recover interval times. The worker owns these counters even under spawn.
    """
    counters = dataset._metrics_publisher._accumulator
    if counters is None:
        return 0, 0
    return counters.fetch_stall_ns, counters.decode_elapsed_ns


class CameraBatches(IterableDataset[DetectorImages]):
    """Let Rerun shard blocks. Shuffle only after resize to avoid retaining whole 1080p decode banks."""

    def __init__(self, dataset: RerunIterableDataset, settings: LoaderSettings, *, held_out: bool = False) -> None:
        self.dataset = dataset
        self.settings = settings
        self.held_out = held_out
        self.epoch: int = 0
        self.previous: tuple[int, int] = (0, 0)

    def images(self) -> Iterator[tuple[DetectorImages, int]]:
        worker = torch.utils.data.get_worker_info()
        rng: random.Random = random.Random(self.settings.seed + self.epoch + (worker.id if worker else 0))
        pool: list[tuple[DetectorImages, int]] = []
        limit: int = 0 if self.held_out else self.settings.shuffle_pool
        for position, sample in enumerate(self.dataset):
            frame = frame_images(cast(dict[str, Tensor], sample))
            if frame is None:
                continue
            if self.held_out:
                segment, index = self.dataset.sample_index.global_to_local(position)
                frame.keys.extend([(segment.segment_id, int(index))] * 4)
            for camera in range(4):
                pool.append((frame, camera))
                if len(pool) > limit:
                    yield pool.pop(rng.randrange(len(pool)))
        rng.shuffle(pool)
        yield from pool

    def __iter__(self) -> Iterator[DetectorImages]:
        # Persistent workers keep their own dataset copy, so each worker advances its block shuffle epoch itself.
        self.dataset.set_epoch(self.epoch)
        for chunk in itertools.batched(self.images(), self.settings.batch_size):
            images: UInt8[Tensor, "m 3 640 640"] = torch.stack([frame.images[i] for frame, i in chunk])
            fetch, decode = _worker_times(self.dataset)
            prev_fetch: int = 0 if fetch < self.previous[0] else self.previous[0]
            prev_decode: int = 0 if decode < self.previous[1] else self.previous[1]
            batch = DetectorImages(
                images.cpu() if self.settings.transfer_to_cpu else images,
                torch.stack([frame.targets[i] for frame, i in chunk]),
                torch.stack([frame.visible[i] for frame, i in chunk]),
                torch.tensor([i for _, i in chunk]),
                [frame.keys[i] for frame, i in chunk] if self.held_out else [],
                (fetch - prev_fetch) / 1e9, (decode - prev_decode) / 1e9,
            )
            self.previous = fetch, decode
            yield batch
        self.epoch += 1


def training_batches(catalog_url: str, segments: list[str], settings: LoaderSettings) -> Iterator[DetectorImages]:
    """Cycle complete shuffled epochs, including each worker's partial final batch."""
    if settings.num_workers:
        torch.multiprocessing.set_start_method("spawn", force=True)
    entry = CatalogClient(catalog_url).get_dataset("RoboCap-10k")
    dataset = _dataset(entry, segments, settings)
    loader = DataLoader(CameraBatches(dataset, settings), batch_size=None, num_workers=settings.num_workers,
                        prefetch_factor=settings.prefetch_factor if settings.num_workers else None,
                        persistent_workers=settings.num_workers > 0, generator=torch.Generator().manual_seed(settings.seed))
    for epoch in itertools.count():
        dataset.set_epoch(epoch)
        produced: bool = False
        for batch in loader:
            produced = True
            yield batch
        if not produced:
            raise ValueError("No trusted RoboCap training images")


def held_out_batches(catalog_url: str, held_out_segments: list[str], settings: LoaderSettings, *, final: bool) -> Iterator[DetectorImages]:
    """Decode deterministic runs once, using only held-out episode ranges and excluding validation from final evaluation."""
    if not held_out_segments:
        raise ValueError("Explicit held-out segments are required")
    entry = CatalogClient(catalog_url).get_dataset("RoboCap-10k")
    full = Curation.from_source(entry.filter_segments(held_out_segments), index="frame")
    table: pa.Table = full.to_arrow()
    bounds: dict[str, tuple[int, int]] = {
        name: (start, end) for name, start, end in zip(table["segment_id"].to_pylist(), table["start"].to_pylist(), table["end"].to_pylist(), strict=True)
    }
    if set(bounds) != set(held_out_segments):
        raise ValueError("Catalog does not contain the requested held-out episodes on frame")
    validation = eval_frames(bounds, {}, runs=1, run_length=2, seed=settings.seed)
    frames = eval_frames(bounds, validation, runs=2, run_length=2, seed=settings.seed + 1) if final else validation
    keys: list[tuple[str, int]] = [(name, frame) for name, values in frames.items() for frame in values]
    if not keys:
        raise ValueError("No room for held-out frame runs")
    ids, indices = zip(*keys, strict=True)
    selection = full.filter_spans(pa.table({"rerun_segment_id": ids, "frame:start": indices, "frame:end": indices}))
    dataset = _dataset(entry, sorted(frames), settings, selection)
    if len(dataset) != len(keys):
        raise ValueError("Catalog sample count differs from the frozen selection")
    produced: bool = False
    for batch in CameraBatches(dataset, settings, held_out=True):
        produced = True
        yield batch
    if not produced:
        raise ValueError("No trusted held-out images")
