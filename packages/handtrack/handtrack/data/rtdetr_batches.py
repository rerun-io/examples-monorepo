"""GPU batches (``DetectorImages``: uint8 images and two fixed hand slots) for the EgoHand RT-DETR hand detector from the catalog: GSI RoboCap-10k and
Gen-HumanEgo, NVDEC-decoded, a Pillow-style bilinear resize of the whole frame to 640x640 on the GPU (no letterbox, as posekit's
``EgoHandDetector`` feeds the stock model), with box labels from ``data.detector_boxes``.

One producer per dataset (``detector_producer``) reads a frozen ``Curation`` with the Rerun dataloader: the video and the label columns
of each curated frame arrive in one fetch block (``label_fields``), ``KeyedBatchNvdecDecoder`` decodes each fetched GOP window on NVDEC
and resizes it to 640x640 on the device. ``RtdetrBatches`` runs the producers on threads and draws each batch half from each dataset's
GPU shuffle pool. Images whose hands have no box are kept (negatives) at their natural rate.
"""

import dataclasses
import itertools
import queue
import threading
from collections.abc import Generator, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from rerun.catalog import CatalogClient, DatasetEntry
from rerun.experimental.dataloader import BlockShuffle, DataSource, Field, RerunIterableDataset
from rerun.experimental.spans import Curation
from torch import Tensor

from handtrack.data.detector_boxes import BoxLabels, DetectorLabelConfig, box_row_labels, box_targets
from handtrack.data.label_fields import LabelColumns, LabelRows, rows_from_samples
from handtrack.data.rerun_source import (
    LABEL_GROUP,
    PASS_STRIDE,
    SourceSpec,
    curated_segments,
    field_labels,
    productive_pass,
    retrying_passes,
    source_spec,
)
from handtrack.models.egohand_rtdetr import INPUT_SIZE

NVDEC_SLICE: int = 32
"""Frames converted to RGB and resized at once (32 x 1080p RGB = 200 MB before the 640x640 resize)."""
DETECTOR_LABELS: dict[str, str] = {"dataforge-gsi-robocap": "coco133", "dataforge-gen-humanego": "coco133_mesh"}
"""Label path per dataset (mix-2's): GSI's shipped joints (the ``hand_mesh`` layer covers only 2,010 of 11,231 episodes); Gen-HumanEgo
with its MANO meshes (mesh trust, other-hand occlusion), so only its episodes with the ``hand_mesh`` layer are used."""


DETECTOR_CAMERAS: dict[str, tuple[int, ...]] = {"dataforge-gsi-robocap": (0, 1, 2, 3), "dataforge-gen-humanego": (0, 1, 2, 3, 4, 5)}
"""Cameras per dataset (indices into ``rerun_source.DATASET_SPECS``' rig). GSI: left/right front and left/right eye; its side cameras
(4, 5) look sideways at the scene, see the wearer's hands in ~3 % of hand slots and mostly other people (box-convention study,
``PROFILE.md``), so they are left out. Gen-HumanEgo: all six see both hands in nearly every frame. Every camera is used as stored: the
stock detector finds hands on GSI's eye cameras as stored and loses most of them turned upright (0.56 -> 0.17 matched)."""
DETECTOR_CONFIGS: dict[str, DetectorLabelConfig] = {
    "dataforge-gsi-robocap": DetectorLabelConfig(box_source="keypoints", box_scale=1.45),
    "dataforge-gen-humanego": DetectorLabelConfig(box_source="mesh", box_scale=1.12),
}
"""The box convention per dataset, matched to the stock EgoHand detector's boxes (study in ``PROFILE.md``): its boxes are the mesh box
x 1.1-1.2 or the keypoint box x 1.4-1.5 (median ratios). Gen-HumanEgo's training episodes all have meshes; GSI's ``hand_mesh`` layer
covers 19 % of episodes, so GSI uses the keypoint box everywhere (one rule per dataset)."""


def detector_spec(dataset: str, dataset_index: int) -> SourceSpec:
    """``rerun_source.source_spec`` with the detector's label path and cameras."""
    spec: SourceSpec = source_spec(dataset, dataset_index)
    return dataclasses.replace(spec, cameras=tuple(spec.cameras[c] for c in DETECTOR_CAMERAS[dataset]), labels=DETECTOR_LABELS[dataset])  # pyrefly: ignore[bad-argument-type]


def frames_curation(dataset: DatasetEntry, frames: dict[str, list[int]]) -> Curation:
    """A curation of exactly the given frames (one-frame spans), e.g. ``apis.train.DetectorHoldout.validation[dataset]``."""
    full: pa.Table = Curation.from_source(dataset.filter_segments(sorted(frames)), index="frame_index").to_arrow()
    segments: list[str] = [s for s in sorted(frames) for _ in frames[s]]
    values: list[int] = [f for s in sorted(frames) for f in frames[s]]
    table: pa.Table = pa.table({"segment_id": pa.array(segments, type=full["segment_id"].type), "start": pa.array(values, type=pa.int64()).cast(full["start"].type),
                                "end": pa.array(values, type=pa.int64()).cast(full["end"].type)}).replace_schema_metadata(full.schema.metadata)
    return Curation.from_arrow(dataset, table)


def to_input(frames: UInt8[Tensor, "n 3 h w"]) -> UInt8[Tensor, "n 3 640 640"]:
    """The detector input of decoded RGB frames, kept 8-bit until batching: Pillow-style bilinear resize of the whole frame."""
    from simplecv.ops.gpu_image import pil_resize

    return pil_resize(frames.float(), (INPUT_SIZE, INPUT_SIZE), "bilinear").to(torch.uint8)


def image_field(spec: SourceSpec, camera: int, device: torch.device) -> Field:
    """Camera ``camera``'s video as 640x640 RGB on ``device``."""
    from simplecv.rerun_dataloader import KeyedBatchNvdecDecoder

    return Field(f"{spec.cameras[camera]}/pinhole/video:VideoStream:sample",
                 decode=KeyedBatchNvdecDecoder(spec.codec, device, max_frames_per_call=NVDEC_SLICE, transform=to_input))


@dataclass(frozen=True, slots=True)
class DetectorImages:
    """Labelled detector inputs of m camera images (hand slot 0 = left, 1 = right), on the device."""

    images: UInt8[Tensor, "m 3 h w"]
    """The detector input (640 x 640), kept 8-bit; the trainer divides by 255 on the device."""
    targets: Float32[Tensor, "m 2 4"]
    """Normalised cxcywh box per hand slot (slot 0 = the wearer's left hand, class 1; slot 1 = right, class 2); NaN where the hand is not
    a target. Augmentation and the loss read these fixed slots; ``models.egohand_rtdetr.detection_loss`` makes transformers' labels."""
    visible: Int64[Tensor, "m 2"]
    camera: Int64[Tensor, "m"]
    """Camera index within the producer's ``SourceSpec.cameras``."""
    keys: list[tuple[str, int]] = field(default_factory=list)
    """(segment, frame_index) per image."""

    def to(self, device: torch.device) -> "DetectorImages":
        """The same images and labels on ``device``."""
        return DetectorImages(self.images.to(device), self.targets.to(device), self.visible.to(device), self.camera.to(device), self.keys)


def segment_targets(labels: BoxLabels, config: DetectorLabelConfig) -> Float32[Tensor, "k c 2 4"]:
    """Every image's targets of one segment's ``BoxLabels`` at once: the producer shares the training process's interpreter lock, so no
    per-image tensor work."""
    boxes: Float32[Tensor, "k c 2 4"] = labels.boxes(config.box_source)
    return torch.stack([box_targets(boxes[:, camera], labels.visible[:, camera], int(width), int(height), config)[0]
                        for camera, (width, height) in enumerate(labels.image_size.tolist())], dim=1)


def detector_producer(spec: SourceSpec, curation: Curation, *, dataset: DatasetEntry, device: torch.device, config: DetectorLabelConfig,
                      endless: bool = False, epoch: int = 0, fetch_block_size: int = 1024, chunk: int = 64,
                      stop: threading.Event | None = None) -> Generator[DetectorImages]:
    """Labelled detector images of ``curation``'s frames, every valid camera of each frame, ``chunk`` at a time. ``endless``: pass after
    pass with seeds ``epoch * PASS_STRIDE + p`` (each pass a fresh ``BlockShuffle`` order), surviving transient catalog failures, a
    pass that yields nothing raises (``productive_pass``) and ``stop`` ends it between passes; otherwise one pass with seed ``epoch``."""
    fields: dict[str, Field] = {f"cam{c}": image_field(spec, c, device) for c in range(len(spec.cameras))}
    setup = field_labels(spec, dataset, curated_segments(spec.dataset, curation, []), keynet=False)
    fields |= setup.fields
    columns: LabelColumns = setup.columns  # pyrefly: ignore[bad-assignment] — 2D-keypoint datasets only
    names: list[str] = columns.all()
    mesh_vertices: int = 0 if setup.faces is None else int(setup.faces.max()) + 1
    stream = RerunIterableDataset(DataSource(dataset, None, curation=curation), index="frame_index", fields=fields, fetch_block_size=fetch_block_size,
                                  shuffle_strategy=BlockShuffle(), decode_threads=len(spec.cameras))

    def one_pass(seed: int) -> Iterator[DetectorImages]:
        stream.set_epoch(seed)
        images: list[Tensor] = []
        # per labelled segment: targets, visible and cameras of its kept images, in ``images`` order
        blocks: list[tuple[Tensor, Tensor, Tensor]] = []
        keys: list[tuple[str, int]] = []
        group: list[dict] = []
        for sample in itertools.chain(stream, [None]):
            if sample is not None:
                group.append(sample)
                if len(group) < LABEL_GROUP:
                    continue
            by_segment: dict[str, list[int]] = {}
            sample_keys: list[tuple[str, int] | None] = [
                next(((v.segment_id, int(v.index)) for c in range(len(spec.cameras)) if (v := item[f"cam{c}"]) is not None), None) for item in group]
            for position, key in enumerate(sample_keys):
                if key is not None:
                    by_segment.setdefault(key[0], []).append(position)
            for segment, positions in by_segment.items():
                frames: list[int] = [sample_keys[p][1] for p in positions]  # pyrefly: ignore[unsupported-operation]
                rows: LabelRows = rows_from_samples(frames, [group[p] for p in positions], names, {}, mesh_vertices=mesh_vertices)
                labels: BoxLabels = box_row_labels(spec.cameras, columns, rows, setup.statics[segment], setup.faces, spec.min_score)
                row_of: dict[int, int] = {int(f): r for r, f in enumerate(rows.frames.tolist())}
                valid: list[list[bool]] = labels.image_valid.tolist()
                kept: list[tuple[int, int]] = []
                for p, frame in zip(positions, frames, strict=True):
                    for c in range(len(spec.cameras)):
                        frame_image = group[p][f"cam{c}"]
                        if frame_image is not None and valid[row_of[frame]][c]:
                            images.append(frame_image.image)
                            kept.append((row_of[frame], c))
                            keys.append((segment, frame))
                if kept:
                    at: Int64[Tensor, "m 2"] = torch.tensor(kept)
                    blocks.append((segment_targets(labels, config)[at[:, 0], at[:, 1]], labels.visible[at[:, 0], at[:, 1]], at[:, 1]))
            group = []
            while len(images) >= chunk or (sample is None and images):
                merged: list[Tensor] = [torch.cat(column) for column in zip(*blocks, strict=True)]
                count: int = min(chunk, len(images))
                yield DetectorImages(torch.stack(images[:count]), merged[0][:count].to(device), merged[1][:count].to(device), merged[2][:count].to(device),
                                     keys[:count])
                images, keys = images[count:], keys[count:]
                blocks = [tuple(column[count:] for column in merged)] if images else []  # pyrefly: ignore[bad-assignment]

    if not endless:
        yield from one_pass(epoch)
        return
    yield from retrying_passes(lambda seed: productive_pass(one_pass(seed), spec.dataset, setup.segments, endless=True),
                               itertools.count(epoch * PASS_STRIDE), spec.dataset, stop=stop)


def concat_images(parts: Sequence[DetectorImages]) -> DetectorImages:
    """``parts`` as one ``DetectorImages``, in order."""
    return DetectorImages(torch.cat([p.images for p in parts]), torch.cat([p.targets for p in parts]), torch.cat([p.visible for p in parts]),
                          torch.cat([p.camera for p in parts]), [k for p in parts for k in p.keys])


def select_images(images: DetectorImages, index: Int64[Tensor, "k"]) -> DetectorImages:
    """The images at ``index``, in that order."""
    return DetectorImages(images.images[index], images.targets[index], images.visible[index], images.camera[index],
                          [images.keys[k] for k in index.tolist()])


def training_producers(client: CatalogClient, segments: dict[str, list[str]], curation_dir: Path, *, device: torch.device, stop: threading.Event,
                       seed: int = 0, epoch: int = 0, fetch_block_size: int = 1024) -> list[Generator[DetectorImages]]:
    """One endless producer per dataset over its training episodes (``segments``, from ``apis.train.training_segments``) of GSI
    RoboCap-10k and Gen-HumanEgo, from each dataset's frozen ``sampled_curation`` (mix-2's runs of 6 frames every 60, at most 25 per
    episode)."""
    from handtrack.data.rerun_source import curation_path, load_curation, sampled_curation

    producers: list[Generator[DetectorImages]] = []
    for index, name in enumerate(DETECTOR_LABELS):
        dataset: DatasetEntry = client.get_dataset(name=name)
        path: Path = sampled_curation(dataset, segments[name], curation_path(curation_dir, name, segments[name], seed), seed=seed)
        producers.append(detector_producer(detector_spec(name, index), load_curation(dataset, path), dataset=dataset, device=device,
                                           config=DETECTOR_CONFIGS[name], endless=True, epoch=epoch, fetch_block_size=fetch_block_size, stop=stop))
    return producers


def validation_images(client: CatalogClient, frames: dict[str, dict[str, list[int]]], *, device: torch.device) -> dict[str, DetectorImages]:
    """The fixed validation subset (``frames``: ``DetectorHoldout.validation``) of each dataset, decoded once and kept on the host (GSI ~3.7k, Gen-HumanEgo
    ~2.7k images, 7.8 GB uint8). Batch it with ``select_images(images, index).to(device)``."""
    out: dict[str, DetectorImages] = {}
    for index, name in enumerate(DETECTOR_LABELS):
        dataset: DatasetEntry = client.get_dataset(name=name)
        chunks: list[DetectorImages] = [chunk.to(torch.device("cpu")) for chunk in detector_producer(
            detector_spec(name, index), frames_curation(dataset, frames[name]), dataset=dataset, device=device,
            config=DETECTOR_CONFIGS[name], fetch_block_size=256)]
        out[name] = concat_images(chunks)
    return out


class RtdetrBatches:
    """Training batches mixed equally from several producers: each runs on its own thread into a bounded queue; each batch takes its
    share of images from producer i's GPU shuffle pool (``pool`` images, drawn rows replaced by fresh ones).

    Iterate for batches. ``stop`` (shared with the producers' ``retrying_passes`` and the trainer's SIGTERM) cancels every wait: puts,
    gets and the next pass; ``close()`` sets it and joins the threads.
    """

    def __init__(self, producers: Sequence[Generator[DetectorImages]], batch_size: int, pool: int = 1024, seed: int = 0,
                 stop: threading.Event | None = None) -> None:
        if batch_size % len(producers):
            raise ValueError(f"batch size {batch_size} does not split evenly over {len(producers)} producers")
        self.counts: list[int] = [batch_size // len(producers)] * len(producers)
        self.pool_size: int = max(pool, max(self.counts))
        self.generator: torch.Generator = torch.Generator().manual_seed(seed)
        self.stop: threading.Event = stop if stop is not None else threading.Event()
        self.queues: list[queue.Queue] = [queue.Queue(maxsize=8) for _ in producers]
        self.pools: list[DetectorImages | None] = [None] * len(producers)
        self.spare: list[DetectorImages | None] = [None] * len(producers)
        self.ended: list[bool] = [False] * len(producers)
        self.threads: list[threading.Thread] = [threading.Thread(target=self._run, args=(p, q), daemon=True, name=f"rtdetr-producer-{i}")
                                                for i, (p, q) in enumerate(zip(producers, self.queues, strict=True))]
        for thread in self.threads:
            thread.start()

    def _put(self, out: queue.Queue, item: object) -> bool:
        """Put ``item`` unless the stream stops first."""
        while not self.stop.is_set():
            try:
                out.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _run(self, producer: Generator[DetectorImages], out: queue.Queue) -> None:
        try:
            for images in producer:
                if not self._put(out, images):
                    return
            self._put(out, StopIteration())
        except BaseException as error:  # noqa: BLE001 — handed to the consumer, which re-raises it (beartype violations included)
            self._put(out, error)
        finally:
            producer.close()  # releases its decoder and dataloader now

    def _get(self, index: int) -> DetectorImages | BaseException:
        """The next item of producer ``index``; StopIteration once the stream stops."""
        while True:
            try:
                return self.queues[index].get(timeout=0.2)
            except queue.Empty:
                if self.stop.is_set():
                    raise StopIteration from None

    def _rows(self, index: int, count: int) -> DetectorImages | None:
        """Up to ``count`` fresh images of producer ``index`` (fewer once its stream ended, None when nothing is left)."""
        parts: list[DetectorImages] = [] if self.spare[index] is None else [self.spare[index]]  # pyrefly: ignore[bad-assignment]
        have: int = sum(part.images.shape[0] for part in parts)
        while have < count and not self.ended[index]:
            item: DetectorImages | BaseException = self._get(index)
            if isinstance(item, StopIteration):
                self.ended[index] = True
            elif isinstance(item, BaseException):
                raise item
            else:
                parts.append(item)
                have += item.images.shape[0]
        if not parts:
            return None
        rows: DetectorImages = concat_images(parts) if len(parts) > 1 else parts[0]
        self.spare[index] = select_images(rows, torch.arange(count, have)) if have > count else None
        return select_images(rows, torch.arange(count)) if have > count else rows

    def _take(self, index: int) -> DetectorImages:
        """``counts[index]`` random images of producer ``index``'s pool. The pool fills to ``pool_size`` once; each draw gathers only the
        drawn rows and overwrites them with fresh ones, so the rest of the pool is never copied. At the end of a finite stream the pool
        drains; StopIteration once it holds fewer than one draw."""
        count: int = self.counts[index]
        pool: DetectorImages | None = self.pools[index]
        if pool is None:
            pool = self._rows(index, self.pool_size)
        if pool is None or pool.images.shape[0] < count:
            raise StopIteration
        drawn: Int64[Tensor, " k"] = torch.randperm(pool.images.shape[0], generator=self.generator)[:count]
        batch: DetectorImages = select_images(pool, drawn)
        fresh: DetectorImages | None = self._rows(index, count)
        if fresh is not None and fresh.images.shape[0] == count:
            for name in ("images", "targets", "visible", "camera"):
                getattr(pool, name)[drawn.to(pool.images.device)] = getattr(fresh, name)
            for row, key in zip(drawn.tolist(), fresh.keys, strict=True):
                pool.keys[row] = key
        else:  # the stream ended: drop the drawn rows and keep the last fresh ones
            kept: Bool[Tensor, " n"] = torch.ones(pool.images.shape[0], dtype=torch.bool)
            kept[drawn] = False
            pool = select_images(pool, kept.nonzero()[:, 0])
            pool = pool if fresh is None else concat_images([pool, fresh])
        self.pools[index] = pool
        return batch

    def __iter__(self) -> "RtdetrBatches":
        return self

    def __next__(self) -> DetectorImages:
        return concat_images([self._take(i) for i in range(len(self.queues))])

    def close(self, timeout: float = 10.0) -> None:
        """Stop the producers and wait up to ``timeout`` seconds for each thread (a catalog fetch in flight may outlive it)."""
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout)


__all__ = ("DETECTOR_CAMERAS", "DETECTOR_CONFIGS", "DETECTOR_LABELS", "DetectorImages", "RtdetrBatches", "concat_images", "detector_producer",
           "detector_spec", "frames_curation", "image_field", "select_images", "to_input", "training_producers", "validation_images")
