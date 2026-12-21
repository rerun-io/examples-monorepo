"""The frozen KeyNet evaluation set: perspective crops cut from catalog frames fixed in code (``keynet_holdout_cuts``).

Segments: UmeTrack / SHOW3D validation users, every labelled HOT3D Quest 3 scene (never trained on), and the frozen detector holdout
of GSI and Gen-HumanEgo (``configs/detector_holdout.json``). HO-Cap (``data.hocap``, never trained on) is an opt-in test set with a
cut list defined by rule, not recorded. Each chunk is cut twice with ``stream.evaluation_augment`` (ground-truth
crop cameras, the clean extrapolated prior, no jitter, presence negatives kept): variant 0 as deployed, variant 1 rolled by a uniform
angle on the whole circle. Every model is then scored on the same crops, cut anew from the catalog at the start of each run.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Float32, Int64, UInt8
from rerun.catalog import DatasetEntry
from simplecv.ops.gpu_image import grey_from_rgb
from torch import Tensor

from handtrack.data.batches import KeyNetBatch
from handtrack.data.catalog import SegmentInfo, _generic_model, list_segments, segment_infos, segment_table, select_split
from handtrack.data.gsi_holdout_cuts import GSI_HOLDOUT_CUTS, GSI_HOLDOUT_SEGMENTS, GSI_ROBOCAP
from handtrack.data.hocap import HOCAP, HOCAP_HOLDOUT_CUTS, HOCAP_HOLDOUT_SEGMENTS
from handtrack.data.keynet_holdout_cuts import HOLDOUT_CUTS, HOLDOUT_SEGMENTS, HoldoutCut
from handtrack.data.keynet_rerun import NVDEC_SLICE, KeyNetCutter, SegmentTruth, coco3d_truth, hand_model_truth, keynet_finish, palm_coefficients
from handtrack.data.rerun_source import DATASET_SPECS, frame_clock
from handtrack.data.stream import KeyNetAugment, KeyNetSamples, evaluation_augment, sample_count, select_samples
from handtrack.train.source import KeyNetValidation

HOLDOUT_DATASETS: tuple[str, ...] = ("dataforge.full.umetrack", "dataforge.full.show3d", "dataforge.full.hot3d-quest3", "gsi-six-view", "dataforge.full.gen-humanego-subset")
VARIANTS: tuple[str, ...] = ("deployed", "rotated")
EVAL_SEGMENTS: dict[str, tuple[str, ...]] = {**HOLDOUT_SEGMENTS, HOCAP: HOCAP_HOLDOUT_SEGMENTS, GSI_ROBOCAP: GSI_HOLDOUT_SEGMENTS,
                                             "dataforge.full.gen-humanego": HOLDOUT_SEGMENTS["dataforge.full.gen-humanego-subset"]}
EVAL_CUTS: dict[str, tuple[HoldoutCut, ...]] = {**HOLDOUT_CUTS, HOCAP: HOCAP_HOLDOUT_CUTS, GSI_ROBOCAP: GSI_HOLDOUT_CUTS,
                                                "dataforge.full.gen-humanego": HOLDOUT_CUTS["dataforge.full.gen-humanego-subset"]}
"""The recorded holdout plus the test-only sets ``load_holdout`` can cut. ``dataforge.full.gen-humanego`` (the whole release, mix-2's
mesh labels) reuses the recorded cuts of the same 40 held-out episodes of ``dataforge.full.gen-humanego-subset``."""


def eval_segments(name: str, held_out: dict[str, list[str]], catalog_url: str) -> list[str]:
    """The segments a dataset is scored on (see the module docstring)."""
    import rerun as rr

    if name in held_out:
        return sorted(held_out[name])
    dataset = rr.catalog.CatalogClient(catalog_url).get_dataset(name)
    split = "test" if name == "dataforge.full.hot3d-quest3" else "val"
    return [info.segment_id for info in select_split(list_segments(dataset, name), split)]


@dataclass(frozen=True, slots=True)
class KeyNetHoldout:
    """The evaluation crops (CPU tensors) and where each came from."""

    samples: KeyNetSamples
    dataset_names: tuple[str, ...]
    """``samples.dataset`` indexes this tuple."""
    camera: Int64[Tensor, "n"]
    """Camera index within its dataset (``rerun_source.DATASET_SPECS``)."""
    variant: Int64[Tensor, "n"]
    """Index into ``VARIANTS``."""


def holdout_augments() -> list[KeyNetAugment]:
    """``VARIANTS``: the evaluation recipe as deployed, then the same rolled by a uniform angle on the whole circle."""
    base: KeyNetAugment = evaluation_augment(KeyNetAugment(negative_margin=0.25))
    return [base, dataclasses.replace(base, max_rotation=math.pi)]


def load_holdout(catalog_url: str, device: torch.device, datasets: tuple[str, ...] = HOLDOUT_DATASETS) -> KeyNetHoldout:
    """Cut the frozen holdout of ``datasets`` from the catalog: decode every (segment, camera)'s ``EVAL_CUTS`` frames once, then replay
    the cuts in their recorded order on the build's generator (CUDA, seed 0), so the random draws (negatives, roll angles) fall as they did.
    The video index of every held-out segment and camera comes from one query per camera (``read_video_indexes``)."""
    import rerun as rr
    from simplecv.catalog_video_reader import open_decoders, read_video_indexes

    if device.type != "cuda":  # a CPU generator draws another sequence from the same seed: another benchmark
        raise ValueError(f"the frozen KeyNet holdout is cut on CUDA (NVDEC, and the build's CUDA generator), not {device}")

    client = rr.catalog.CatalogClient(catalog_url)
    parts: list[KeyNetSamples] = []
    cameras: list[Tensor] = []
    variants: list[Tensor] = []
    for index, name in enumerate(datasets):
        dataset = client.get_dataset(name)
        segments: tuple[str, ...] = EVAL_SEGMENTS[name]
        wanted: dict[tuple[str, int], list[int]] = {}
        for cut in EVAL_CUTS[name]:
            wanted.setdefault((segments[cut.segment], cut.camera), []).extend(cut.frames)
        images: dict[tuple[str, int, int], Tensor] = {}
        entities: list[str] = [f"{camera}/pinhole/video" for camera in DATASET_SPECS[name][0]]
        clock: str = frame_clock(dataset)
        indexes = read_video_indexes(dataset, sorted({segment for segment, _ in wanted}), entities, clock)
        for (segment, camera), frames in wanted.items():  # as SegmentNvdecDecoder.decode: frame_index -> sample, NVDEC_SLICE frames a call
            stream = indexes[segment][camera]
            decoder = open_decoders(dataset, segment, [stream.entity], clock, device, streams=[stream])[0]
            values: list[int] = sorted(set(frames))
            positions: list[int] = (np.searchsorted(decoder.index.times, values, side="right") - 1).tolist()
            for first in range(0, len(values), NVDEC_SLICE):
                grey: Tensor = grey_from_rgb(decoder.get_frames_at(positions[first : first + NVDEC_SLICE]))
                images.update({(segment, camera, value): image for value, image in zip(values[first : first + NVDEC_SLICE], grey.cpu(), strict=True)})
        # Mesh labels (``coco133_mesh``) are read on the cut frames only.
        cut_frames: dict[str, Int64[np.ndarray, "n"]] = {}
        for (segment, _), frames in wanted.items():
            cut_frames[segment] = np.union1d(cut_frames.get(segment, np.zeros(0, dtype=np.int64)), np.asarray(frames, dtype=np.int64))
        cutter = KeyNetCutter(index, holdout_augments(), device, torch.Generator(device=device).manual_seed(0))
        truth_of: Callable[[str], SegmentTruth] = segment_truths(dataset, name, cut_frames)
        for cut in EVAL_CUTS[name]:
            segment = segments[cut.segment]
            truth: SegmentTruth = truth_of(segment)
            rows: Int64[Tensor, "m"] = torch.from_numpy(truth.row_of_frame[list(cut.frames)])
            chunk: UInt8[Tensor, "m h w"] = torch.stack([images[(segment, cut.camera, value)] for value in cut.frames])
            for samples, camera, variant in cutter.cut(truth, cut.camera, chunk, rows):
                parts.append(KeyNetSamples(**{f.name: getattr(samples, f.name).cpu() for f in dataclasses.fields(samples)}))
                cameras.append(torch.full((sample_count(samples),), camera, dtype=torch.int64))
                variants.append(torch.full((sample_count(samples),), variant, dtype=torch.int64))
        print(f"holdout {name}: {len(EVAL_CUTS[name])} cuts from {len(segments)} segments", flush=True)
    merged: KeyNetSamples = KeyNetSamples(**{f.name: torch.cat([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(parts[0])})
    return KeyNetHoldout(merged, datasets, torch.cat(cameras), torch.cat(variants))


def segment_truths(dataset: DatasetEntry, name: str, cut_frames: dict[str, Int64[np.ndarray, "n"]]) -> Callable[[str], SegmentTruth]:
    """A whole segment's KeyNet truth from its own queries, cached (``hand_model_truth``, ``coco3d_truth``): the last segment's, or the
    last 16 for mesh labels, whose cuts interleave segments; their meshes are read on ``cut_frames`` only."""
    labels: str = DATASET_SPECS[name][2]
    infos: dict[str, SegmentInfo] = {i.segment_id: i for i in segment_infos(name, segment_table(dataset))} if labels == "hand_model" else {}
    rest: Float32[Tensor, "21 3"] = _generic_model().landmark_rest_positions.float()

    @functools.lru_cache(maxsize=16 if labels == "coco133_mesh" else 1)
    def truth(segment: str) -> SegmentTruth:
        if labels == "hand_model":
            return hand_model_truth(dataset, name, segment, infos)
        return coco3d_truth(dataset, name, segment, palm_coefficients(rest), rest, cut_frames.get(segment) if labels == "coco133_mesh" else None)

    return truth


class HoldoutSource:
    """A validation ``BatchSource`` over one variant of a ``KeyNetHoldout``, with exact metadata (``KeyNetValidationSource``)."""

    def __init__(self, holdout: KeyNetHoldout, batch_size: int, device: torch.device | str, variant: int = 0) -> None:
        chosen: Int64[Tensor, "m"] = (holdout.variant == variant).nonzero()[:, 0]
        # A seeded permutation: the file is one dataset after another, so any prefix (a capped validation pass) covers every dataset.
        order: Int64[Tensor, "m"] = chosen[torch.randperm(len(chosen), generator=torch.Generator().manual_seed(0))]
        self.samples: KeyNetSamples = select_samples(holdout.samples, order)
        self.samples = KeyNetSamples(**{f.name: getattr(self.samples, f.name).to(device) for f in dataclasses.fields(self.samples)})
        self.batch_size: int = batch_size
        self.position: int = 0
        self.last: KeyNetSamples | None = None
        self.finish = keynet_finish(None)
        self.generator: torch.Generator = torch.Generator(device=device).manual_seed(0)

    def start_epoch(self, epoch: int) -> None:
        del epoch
        self.position = 0

    def next_keynet_batch(self) -> KeyNetBatch | None:
        total: int = sample_count(self.samples)
        if self.position >= total:
            return None
        index: Int64[Tensor, "b"] = torch.arange(self.position, min(total, self.position + self.batch_size), device=self.samples.crops.device)
        self.position += self.batch_size
        self.last = select_samples(self.samples, index)
        return self.finish(self.last, self.generator)

    def next_detnet_batch(self) -> None:
        raise RuntimeError("the KeyNet holdout feeds KeyNet only")

    def keynet_validation(self) -> KeyNetValidation:
        if self.last is None:
            raise RuntimeError("keynet_validation before the first batch")
        return KeyNetValidation(crop_from_net=self.last.crop_from_net, points_crop=self.last.points_crop, distance_mm=self.last.d_rel_mm)

    def cancel(self) -> None:
        pass

    def close(self) -> None:
        pass
