"""The frozen KeyNet evaluation set: perspective crops cut from catalog frames fixed in code (``keynet_holdout_cuts``).

Segments: UmeTrack / SHOW3D validation users, every labelled HOT3D Quest 3 scene (never trained on), and the frozen detector holdout
of GSI and Gen-HumanEgo (``configs/detector_holdout.json``). HO-Cap (``data.hocap``, never trained on) is an opt-in test set with a
cut list defined by rule, not recorded. Each chunk is cut twice with ``stream.evaluation_augment`` (ground-truth
crop cameras, the clean extrapolated prior, no jitter, presence negatives kept): variant 0 as deployed, variant 1 rolled by a uniform
angle on the whole circle. Every model is then scored on the same crops, cut anew from the catalog at the start of each run.
"""

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Int64, UInt8
from torch import Tensor

from handtrack.data.batches import KeyNetBatch
from handtrack.data.catalog import list_segments, select_split
from handtrack.data.gsi_holdout_cuts import GSI_HOLDOUT_CUTS, GSI_HOLDOUT_SEGMENTS, GSI_ROBOCAP
from handtrack.data.hocap import HOCAP, HOCAP_HOLDOUT_CUTS, HOCAP_HOLDOUT_SEGMENTS
from handtrack.data.keynet_holdout_cuts import HOLDOUT_CUTS, HOLDOUT_SEGMENTS, HoldoutCut
from handtrack.data.keynet_rerun import NVDEC_SLICE, KeyNetCutter, keynet_finish
from handtrack.data.luma import grey_from_rgb
from handtrack.data.rerun_source import DATASET_SPECS
from handtrack.data.stream import KeyNetAugment, KeyNetSamples, evaluation_augment, sample_count, select_samples
from handtrack.train.source import KeyNetValidation

HOLDOUT_DATASETS: tuple[str, ...] = ("dataforge-umetrack", "dataforge-show3d", "dataforge-hot3d-quest3", "gsi-six-view", "dataforge-gen-humanego-subset")
VARIANTS: tuple[str, ...] = ("deployed", "rotated")
EVAL_SEGMENTS: dict[str, tuple[str, ...]] = {**HOLDOUT_SEGMENTS, HOCAP: HOCAP_HOLDOUT_SEGMENTS, GSI_ROBOCAP: GSI_HOLDOUT_SEGMENTS,
                                             "dataforge-gen-humanego": HOLDOUT_SEGMENTS["dataforge-gen-humanego-subset"]}
EVAL_CUTS: dict[str, tuple[HoldoutCut, ...]] = {**HOLDOUT_CUTS, HOCAP: HOCAP_HOLDOUT_CUTS, GSI_ROBOCAP: GSI_HOLDOUT_CUTS,
                                                "dataforge-gen-humanego": HOLDOUT_CUTS["dataforge-gen-humanego-subset"]}
"""The recorded holdout plus the test-only sets ``load_holdout`` can cut. ``dataforge-gen-humanego`` (the whole release, mix-2's
mesh labels) reuses the recorded cuts of the same 40 held-out episodes of ``dataforge-gen-humanego-subset``."""


def eval_segments(name: str, held_out: dict[str, list[str]], catalog_url: str) -> list[str]:
    """The segments a dataset is scored on (see the module docstring)."""
    import rerun as rr

    if name in held_out:
        return sorted(held_out[name])
    dataset = rr.catalog.CatalogClient(catalog_url).get_dataset(name)
    split = "test" if name == "dataforge-hot3d-quest3" else "val"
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


def load_holdout(catalog_url: str, device: torch.device, datasets: tuple[str, ...] = HOLDOUT_DATASETS, rrd: bool = False) -> KeyNetHoldout:
    """Cut the frozen holdout of ``datasets`` from the catalog: decode every (segment, camera)'s ``EVAL_CUTS`` frames once, then replay
    the cuts in their recorded order on the build's generator (CUDA, seed 0), so the random draws (negatives, roll angles) fall as they did.
    ``rrd``: decode the frames from each segment's base ``.rrd`` file (``data.rrd_frames``, the same samples and the same NVDEC decode)
    instead of through the catalog's video queries, which take seconds per (segment, camera)."""
    import rerun as rr
    from simplecv.catalog_video_reader import open_decoders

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
        if rrd:
            images = _rrd_images(dataset, name, wanted, device)
        for (segment, camera), frames in wanted.items() if not rrd else ():  # as SegmentNvdecDecoder.decode: frame_index -> sample, NVDEC_SLICE frames a call
            entity: str = f"{DATASET_SPECS[name][0][camera]}/pinhole/video".lstrip("/")
            decoder = open_decoders(dataset, segment, [entity], "frame_index", device)[0]
            values: list[int] = sorted(set(frames))
            positions: list[int] = (np.searchsorted(decoder.index.times, values, side="right") - 1).tolist()
            for first in range(0, len(values), NVDEC_SLICE):
                grey: Tensor = grey_from_rgb(decoder.get_frames_at(positions[first : first + NVDEC_SLICE]))
                images.update({(segment, camera, value): image for value, image in zip(values[first : first + NVDEC_SLICE], grey.cpu(), strict=True)})
        # Mesh labels (``coco133_mesh``) are read on the cut frames only.
        cut_frames: dict[str, Int64[np.ndarray, "n"]] = {}
        for (segment, _), frames in wanted.items():
            cut_frames[segment] = np.union1d(cut_frames.get(segment, np.zeros(0, dtype=np.int64)), np.asarray(frames, dtype=np.int64))
        cutter = KeyNetCutter(dataset, name, index, holdout_augments(), device, torch.Generator(device=device).manual_seed(0),
                              frames=cut_frames if DATASET_SPECS[name][2] == "coco133_mesh" else None)
        for cut in EVAL_CUTS[name]:
            segment = segments[cut.segment]
            rows: Int64[Tensor, "m"] = torch.from_numpy(cutter.truth(segment).row_of_frame[list(cut.frames)])
            chunk: UInt8[Tensor, "m h w"] = torch.stack([images[(segment, cut.camera, value)] for value in cut.frames])
            for samples, camera, variant in cutter.cut(segment, cut.camera, chunk, rows):
                parts.append(KeyNetSamples(**{f.name: getattr(samples, f.name).cpu() for f in dataclasses.fields(samples)}))
                cameras.append(torch.full((sample_count(samples),), camera, dtype=torch.int64))
                variants.append(torch.full((sample_count(samples),), variant, dtype=torch.int64))
        print(f"holdout {name}: {len(EVAL_CUTS[name])} cuts from {len(segments)} segments", flush=True)
    merged: KeyNetSamples = KeyNetSamples(**{f.name: torch.cat([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(parts[0])})
    return KeyNetHoldout(merged, datasets, torch.cat(cameras), torch.cat(variants))


def _rrd_images(dataset, name: str, wanted: dict[tuple[str, int], list[int]], device: torch.device) -> dict[tuple[str, int, int], Tensor]:
    """``load_holdout``'s decoded luma per (segment, camera, frame_index) from the base ``.rrd`` files, joined exactly on
    ``frame_index``.

    Raises:
        ValueError: a cut frame has no sample of its own in the camera's video (no neighbouring image is substituted).
    """
    from handtrack.data.rrd_frames import base_paths, decode_frames, read_videos

    paths: dict[str, str] = base_paths(dataset)
    images: dict[tuple[str, int, int], Tensor] = {}
    for segment in sorted({segment for segment, _ in wanted}):
        videos = read_videos(paths[segment], DATASET_SPECS[name][0])
        for (owner, camera), frames in wanted.items():
            if owner != segment:
                continue
            video = videos[camera]
            values: Int64[np.ndarray, "m"] = np.asarray(sorted(set(frames)), dtype=np.int64)
            kept, grey = decode_frames(video, values, device, grey_from_rgb)
            if len(kept) != len(values):
                raise ValueError(f"{name} {segment} camera {camera}: frames {sorted(set(values.tolist()) - set(kept.tolist()))} have no decodable sample")
            images.update({(segment, camera, int(v)): image for v, image in zip(kept.tolist(), grey.cpu(), strict=True)})
    return images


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
