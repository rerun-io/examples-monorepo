"""Hybrid matcher: pose-guided MNN for low roll, FlexGlue anchors and batched LightGlue+ for high roll.

Descriptors stay in host RAM (`ResidentFeatureCache`) and are paged onto CUDA through a fixed-budget LRU cache
(`GpuFeatureCache`) sized from free GPU memory, so VRAM stays bounded independent of capture length.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from itertools import islice
from pathlib import Path
from typing import Final, Literal

import numpy as np
import pycolmap
import torch
from jaxtyping import Bool, Float, Float16, Float32, Int32, Int64
from torch import Tensor
from trtkit.tensorrt_runtime import TensorRtDynamicRuntime

from colsfm.database import Descriptors, ImagePair, Keypoints, MatchIndices, read_keypoints_batch
from colsfm.features import BLOB_MAX_KEYPOINTS, ResidentFeatureCache
from colsfm.frame_manifest import FrameSource
from colsfm.frames_meta import FRAMES_META_NAME, KeyframeMeta, read_frames_meta
from colsfm.inference import available_cuda_memory_bytes, release_cuda_cache
from colsfm.loop_pose import bearings_of
from colsfm.matching import (
    MatchingOptions,
    MatchReport,
    PairMatchStats,
    require_no_geometries,
    spatial_cap,
    verification_options,
    verifier_inputs,
    write_and_count,
)
from colsfm.matching_trt import normalize_keypoints_raco
from colsfm.model_assets import RACO_BATCHED_LIGHTGLUE_ONNX_PATH, RACO_BATCHED_LIGHTGLUE_TOP_K
from colsfm.retrieval import ALIKED_DESCRIPTOR_DIM
from colsfm.tensorrt_runtime import ShapeProfile, resolve_engine
from colsfm.verification import ChunkedVerifier, PairToVerify

ROLL_THRESHOLD_DEG: Final[float] = 30.0
ANCHOR_RIG_STRIDE: Final[int] = 6
ANCHOR_MIN_PER_CAMERA_PAIR: Final[int] = 12
HIGH_ROLL_TOP_K: Final[int] = RACO_BATCHED_LIGHTGLUE_TOP_K
EPIPOLAR_TOLERANCE_DEG: Final[float] = 5.0
MNN_RATIO: Final[float] = 0.92
MNN_MIN_COSINE: Final[float] = 0.60

GUIDED_BATCH_SIZE: Final[int] = 64
"""Pairs per guided-MNN GPU mini-batch (at most 128 distinct images active at once)."""

LEARNED_BATCH_SIZE: Final[int] = 16
"""Pairs per batched LightGlue+ GPU mini-batch (at most 32 distinct images active at once)."""

MIN_GPU_FEATURE_SLOTS: Final[int] = 2 * GUIDED_BATCH_SIZE
"""Lower bound on GPU LRU slots so every mini-batch fits simultaneously without thrashing."""

MAX_GPU_FEATURE_CACHE_BYTES: Final[int] = 4 << 30
"""Hard ceiling (4 GiB) on GPU feature LRU memory, independent of capture length."""

MIN_GPU_FEATURE_CACHE_BYTES: Final[int] = 64 << 20
"""Floor (64 MiB) before falling back to `MIN_GPU_FEATURE_SLOTS`."""

CacheMode = Literal["guided", "lightglue"]


def epipolar_mask(
    first: Float32[Tensor, "b n 3"],
    second: Float32[Tensor, "b m 3"],
    rotation: Float32[Tensor, "b 3 3"],
    translation: Float32[Tensor, "b 3"],
    tolerance_deg: float = EPIPOLAR_TOLERANCE_DEG,
) -> Bool[Tensor, "b n m"]:
    """Test plane distance on the unit sphere, or ray agreement for coincident optical centres."""
    rotated: Float32[Tensor, "b n 3"] = first @ rotation.transpose(1, 2)
    baseline: Float32[Tensor, "b 1 1"] = translation.norm(dim=1)[:, None, None]
    pure: Bool[Tensor, "b 1 1"] = baseline <= 1e-4
    normal: Float32[Tensor, "b n 3"] = torch.linalg.cross(translation[:, None] / baseline.clamp_min(1e-4), rotated)
    # The epipole defines no plane, so a zero normal must accept every ray.
    angle: float = math.radians(tolerance_deg)
    axis: Float32[Tensor, "b n 3"] = torch.where(pure, -rotated, normal)
    residual: Float32[Tensor, "b n m"] = axis @ second.transpose(1, 2)
    limit: Float32[Tensor, "b n 1"] = torch.where(pure, -math.cos(angle), normal.norm(dim=2, keepdim=True) * math.sin(angle))
    return (residual <= limit) & (residual >= torch.where(pure, -2.0, -limit))


def mutual_matches(similarity: Float[Tensor, "b n m"], ratio: float = MNN_RATIO, min_cosine: float = MNN_MIN_COSINE) -> Int64[Tensor, "b n"]:
    """Return target indices or -1. Consume the masked similarities to avoid a second dense buffer."""
    best, target = similarity.max(dim=2)
    source: Int64[Tensor, "b n"] = similarity.argmax(dim=1).gather(1, target)
    mutual: Bool[Tensor, "b n"] = source == torch.arange(similarity.shape[1], device=similarity.device)
    similarity.scatter_(2, target.unsqueeze(-1), -torch.inf)
    runner_up: Float32[Tensor, "b n"] = similarity.amax(dim=2).float()
    # Squared Euclidean distances on L2-normalized descriptors equal 2*(1-cosine).
    distinct: Bool[Tensor, "b n"] = (1.0 - best.float()) <= ratio**2 * (1.0 - runner_up)
    return torch.where(mutual & distinct & (runner_up < best) & (best >= min_cosine), target, -1)


def select_revisit_anchors(
    pairs: Sequence[ImagePair],
    keyframes: Mapping[int, KeyframeMeta],
    *,
    rig_stride: int = ANCHOR_RIG_STRIDE,
    min_per_camera_pair: int = ANCHOR_MIN_PER_CAMERA_PAIR,
) -> tuple[list[ImagePair], list[ImagePair]]:
    """Pick one overlapping view per rig-time cell, then cover underrepresented camera pairs."""
    if not pairs or rig_stride <= 1:
        return list(pairs), []
    indices: dict[int, int] = {ts: idx for idx, ts in enumerate(sorted({f.timestamp_microseconds for f in keyframes.values()}))}
    best: dict[tuple[int, int], tuple[float, ImagePair]] = {}
    groups: dict[tuple[int, int], list[tuple[int, int, float, ImagePair]]] = {}
    for pair in pairs:
        left, right = keyframes[pair[0]], keyframes[pair[1]]
        start, end = sorted((indices[left.timestamp_microseconds], indices[right.timestamp_microseconds]))
        cell: tuple[int, int] = (start // rig_stride, end // rig_stride)
        a, b = left.world_T_cam, right.world_T_cam
        score: float = -float(np.dot(a.rotation.matrix()[:, 2], b.rotation.matrix()[:, 2])) + 0.1 * float(np.linalg.norm(a.translation - b.translation))
        if cell not in best or score < best[cell][0]:
            best[cell] = (score, pair)
        if min_per_camera_pair:
            cam_pair: tuple[int, int] = (min(left.camera_params_id, right.camera_params_id), max(left.camera_params_id, right.camera_params_id))
            groups.setdefault(cam_pair, []).append((start, end, score, pair))

    chosen: set[ImagePair] = {pair for _, pair in best.values()}
    for group in groups.values():
        need: int = min_per_camera_pair - sum(pair in chosen for *_, pair in group)
        if need > 0:
            step: int = max(1, len(group) // min_per_camera_pair)
            chosen.update(islice((pair for *_, pair in sorted(group)[::step][:min_per_camera_pair] if pair not in chosen), need))
    return [pair for pair in pairs if pair in chosen], [pair for pair in pairs if pair not in chosen]


def batched_runtime() -> TensorRtDynamicRuntime:
    """Build the fixed K-point LightGlue+ TensorRT engine once per machine."""
    profiles: dict[str, ShapeProfile] = {
        name: ((1, HIGH_ROLL_TOP_K, d), (16, HIGH_ROLL_TOP_K, d), (32, HIGH_ROLL_TOP_K, d))
        for name, d in (("kpts0", 2), ("kpts1", 2), ("desc0", ALIKED_DESCRIPTOR_DIM), ("desc1", ALIKED_DESCRIPTOR_DIM))
    }
    return TensorRtDynamicRuntime(resolve_engine(RACO_BATCHED_LIGHTGLUE_ONNX_PATH, profiles), direct_binding=True)


def gpu_feature_cache_budget_bytes(available_bytes: int | None = None) -> int:
    """Budget at most 25 % of free GPU memory, capped at `MAX_GPU_FEATURE_CACHE_BYTES` (4 GiB)."""
    if available_bytes is None:
        available_bytes, _ = available_cuda_memory_bytes()
    return min(MAX_GPU_FEATURE_CACHE_BYTES, max(MIN_GPU_FEATURE_CACHE_BYTES, available_bytes // 4))


def gpu_feature_cache_slots(
    num_images: int,
    width: int,
    mode: CacheMode,
    *,
    budget_bytes: int | None = None,
    min_slots: int = MIN_GPU_FEATURE_SLOTS,
) -> int:
    """Compute bounded GPU LRU slot count for `num_images`, never exceeding `budget_bytes` (except `min_slots`)."""
    if num_images <= 0:
        return 0
    aux_dim: int = 3 if mode == "guided" else 2
    bytes_per_slot: int = width * (ALIKED_DESCRIPTOR_DIM * 2 + aux_dim * 4) + 8
    budget: int = gpu_feature_cache_budget_bytes() if budget_bytes is None else budget_bytes
    return min(num_images, max(min_slots, budget // bytes_per_slot))


class GpuFeatureCache:
    """Bounded fixed-capacity GPU LRU cache backed by the single host `ResidentFeatureCache` (or SQLite fallback)."""

    def __init__(
        self,
        *,
        mode: CacheMode,
        ids: Sequence[int],
        cameras: Mapping[int, pycolmap.Camera],
        feature_cache: ResidentFeatureCache | None = None,
        database: pycolmap.Database | None = None,
        database_path: Path | None = None,
        budget_bytes: int | None = None,
        max_slots: int | None = None,
        device: str | torch.device = "cuda",
    ) -> None:
        self.mode: CacheMode = mode
        self.cameras: Mapping[int, pycolmap.Camera] = cameras
        self.feature_cache: ResidentFeatureCache | None = feature_cache
        self.database: pycolmap.Database | None = database
        self.device: torch.device = torch.device(device)
        if feature_cache is not None:
            self.pixels: dict[int, Keypoints] = {image: feature_cache.images[image].keypoints_xy for image in ids}
        elif database_path is not None:
            self.pixels = read_keypoints_batch(database_path, ids)
        else:
            raise ValueError("GpuFeatureCache requires either feature_cache or database_path")
        max_n: int = max((len(self.pixels[image]) for image in ids), default=0)
        if max_n > BLOB_MAX_KEYPOINTS:
            raise ValueError(f"Expected up to {BLOB_MAX_KEYPOINTS} RaCo features per image, got {max_n}")
        self.width: int = HIGH_ROLL_TOP_K if mode == "lightglue" else max(max_n, 1)
        self.aux_dim: int = 3 if mode == "guided" else 2
        if max_slots is not None:
            self.capacity: int = min(len(ids), max_slots)
        else:
            self.capacity = gpu_feature_cache_slots(len(ids), self.width, mode, budget_bytes=budget_bytes)
        self.descriptors: Float16[Tensor, "slots width 128"] = torch.zeros(
            (self.capacity, self.width, ALIKED_DESCRIPTOR_DIM), device=self.device, dtype=torch.float16
        )
        self.aux: Float32[Tensor, "slots width aux_dim"] = torch.zeros(
            (self.capacity, self.width, self.aux_dim), device=self.device, dtype=torch.float32
        )
        self.counts: Int64[Tensor, "slots"] = torch.zeros(self.capacity, device=self.device, dtype=torch.int64)
        self.slots: OrderedDict[int, int] = OrderedDict()
        self.order: dict[int, Int64[np.ndarray, "kept"]] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.evictions: int = 0

    def _host_descriptors_fp16(self, image_id: int) -> Float16[Tensor, "k 128"]:
        if self.feature_cache is not None:
            return self.feature_cache.images[image_id].descriptors_fp16
        if self.database is None:
            raise ValueError("Database handle required when feature_cache is None")
        raw: Descriptors = np.asarray(self.database.read_descriptors(image_id), dtype=np.float32)
        n: int = len(self.pixels[image_id])
        if raw.shape != (n, ALIKED_DESCRIPTOR_DIM):
            raise ValueError(f"Expected ({n}, {ALIKED_DESCRIPTOR_DIM}) RaCo descriptors for image {image_id}")
        return torch.nn.functional.normalize(torch.from_numpy(raw), dim=-1).half()

    def ensure_batch(self, image_ids: Sequence[int]) -> dict[int, int]:
        """Ensure every image in `image_ids` is resident in the GPU LRU and return `image_id -> slot`."""
        unique: list[int] = list(dict.fromkeys(image_ids))
        if len(unique) > self.capacity:
            raise ValueError(f"Mini-batch needs {len(unique)} distinct images, exceeding GPU cache capacity {self.capacity}")
        missing: list[int] = []
        for image_id in unique:
            if image_id in self.slots:
                self.slots.move_to_end(image_id)
                self.hits += 1
            else:
                missing.append(image_id)
        if missing:
            m: int = len(missing)
            stage_desc: Float16[Tensor, "m width 128"] = torch.zeros((m, self.width, ALIKED_DESCRIPTOR_DIM), dtype=torch.float16)
            stage_aux: Float32[np.ndarray, "m width aux_dim"] = np.zeros((m, self.width, self.aux_dim), dtype=np.float32)
            stage_counts: Int64[np.ndarray, "m"] = np.zeros(m, dtype=np.int64)
            assigned: list[int] = []
            for k, image_id in enumerate(missing):
                if len(self.slots) < self.capacity:
                    slot: int = len(self.slots)
                else:
                    _, slot = self.slots.popitem(last=False)
                    self.evictions += 1
                self.slots[image_id] = slot
                assigned.append(slot)
                xy: Keypoints = self.pixels[image_id]
                camera: pycolmap.Camera = self.cameras[image_id]
                desc_fp16: Float16[Tensor, "n 128"] = self._host_descriptors_fp16(image_id)
                if self.mode == "guided":
                    n: int = len(xy)
                    if n:
                        stage_desc[k, :n] = desc_fp16
                        stage_aux[k, :n] = bearings_of(camera, xy.astype(np.float64))
                    stage_counts[k] = n
                else:
                    selected: Int64[np.ndarray, "kept"] | None = self.order.get(image_id)
                    if selected is None:
                        selected = (
                            np.argsort(-self.feature_cache.images[image_id].scores, kind="stable")[:HIGH_ROLL_TOP_K].astype(np.int64, copy=False)
                            if self.feature_cache is not None
                            else np.arange(min(HIGH_ROLL_TOP_K, len(xy)), dtype=np.int64)
                        )
                        self.order[image_id] = selected
                    n = len(selected)
                    if n:
                        stage_desc[k, :n] = desc_fp16[selected]
                        stage_aux[k, :n] = normalize_keypoints_raco(xy[selected], camera.width, camera.height)[0]
                    stage_counts[k] = n
            slot_idx: Int64[Tensor, "m"] = torch.tensor(assigned, device=self.device, dtype=torch.int64)
            self.descriptors.index_copy_(0, slot_idx, stage_desc.to(self.device))
            self.aux.index_copy_(0, slot_idx, torch.from_numpy(stage_aux).to(self.device))
            self.counts.index_copy_(0, slot_idx, torch.from_numpy(stage_counts).to(self.device))
            self.misses += m
        return {image_id: self.slots[image_id] for image_id in unique}


def open_feature_cache(
    mode: CacheMode,
    path: Path,
    ids: list[int],
    cameras: dict[int, pycolmap.Camera],
    feature_cache: ResidentFeatureCache | None = None,
    *,
    database: pycolmap.Database | None = None,
    budget_bytes: int | None = None,
    max_slots: int | None = None,
    device: str | torch.device = "cuda",
) -> GpuFeatureCache:
    """Create a bounded GPU LRU cache for one matching pass (`guided` or `lightglue`)."""
    return GpuFeatureCache(
        mode=mode,
        ids=ids,
        cameras=cameras,
        feature_cache=feature_cache,
        database=database,
        database_path=path,
        budget_bytes=budget_bytes,
        max_slots=max_slots,
        device=device,
    )


def match_chunks(
    pairs: list[ImagePair],
    cache: GpuFeatureCache,
    options: MatchingOptions,
    poses: dict[int, pycolmap.Rigid3d],
    runtime: TensorRtDynamicRuntime | None,
) -> Iterator[list[PairToVerify]]:
    """Download one verifier chunk at a time, paging features through `cache` in bounded GPU memory."""
    if not pairs:
        return
    use_cuda: bool = cache.device.type == "cuda"
    base_batch: int = GUIDED_BATCH_SIZE if runtime is None else LEARNED_BATCH_SIZE
    batch_size: int = min(base_batch, max(1, cache.capacity // 2))
    stride: int = options.verify.verify_chunk_pairs

    def enqueue(start: int) -> tuple[list[ImagePair], Int32[Tensor, "b n"] | Int64[Tensor, "b n"], torch.cuda.Event | None]:
        chunk: list[ImagePair] = pairs[start : start + stride]
        results: list[Int64[Tensor, "b n"] | Int32[Tensor, "b n"]] = []
        for offset in range(0, len(chunk), batch_size):
            mini: list[ImagePair] = chunk[offset : offset + batch_size]
            slot_map: dict[int, int] = cache.ensure_batch([image for pair in mini for image in pair])
            left: Int64[Tensor, "b"] = torch.tensor([slot_map[i] for i, _ in mini], device=cache.device, dtype=torch.int64)
            right: Int64[Tensor, "b"] = torch.tensor([slot_map[j] for _, j in mini], device=cache.device, dtype=torch.int64)
            first: Float16[Tensor, "b n 128"] = cache.descriptors.index_select(0, left)
            second: Float16[Tensor, "b n 128"] = cache.descriptors.index_select(0, right)
            if runtime is None:
                relative: Float32[Tensor, "b 3 4"] = torch.tensor(
                    np.stack([(poses[j].inverse() * poses[i]).matrix() for i, j in mini]), device=cache.device, dtype=torch.float32
                )
                similarity: Float16[Tensor, "b n m"] = first @ second.transpose(1, 2)
                similarity.masked_fill_(
                    ~epipolar_mask(cache.aux[left], cache.aux[right], relative[:, :, :3], relative[:, :, 3]), -torch.inf
                )
                results.append(mutual_matches(similarity))
            else:
                outputs: dict[str, Tensor] = runtime(
                    {"desc0": first, "desc1": second, "kpts0": cache.aux[left], "kpts1": cache.aux[right]}
                )
                source: Int32[Tensor, "b n"] = outputs["source"]
                accepted: Bool[Tensor, "b n"] = (
                    (outputs["scores"] > options.tensorrt_min_score)
                    & (source < cache.counts[left, None])
                    & (torch.arange(source.shape[1], device=cache.device) < cache.counts[right, None])
                )
                results.append(torch.where(accepted, source, -1))
        result: Int32[Tensor, "b n"] | Int64[Tensor, "b n"] = torch.cat(results)
        if use_cuda:
            host: Int32[Tensor, "b n"] | Int64[Tensor, "b n"] = torch.empty_like(result, device="cpu", pin_memory=True)
            host.copy_(result, non_blocking=True)
            event: torch.cuda.Event = torch.cuda.Event()
            event.record()
            ready: torch.cuda.Event | None = event
        else:
            host = result.cpu()
            ready = None
        return chunk, host, ready

    # Submit the next chunk before waiting for this one so verification and SQLite writes overlap GPU work.
    pending = enqueue(0)
    for start in range(0, len(pairs), stride):
        chunk, host, ready_event = pending
        if start + stride < len(pairs):
            pending = enqueue(start + stride)
        if ready_event is not None:
            ready_event.synchronize()
        ready: list[PairToVerify] = []
        for pair, row in zip(chunk, host.numpy(), strict=True):
            if runtime is not None:
                left_ids, right_ids = cache.order[pair[0]], cache.order[pair[1]]
                src = row[: len(right_ids)]
                valid = (src >= 0) & (src < len(left_ids))
                matches: MatchIndices = np.column_stack((left_ids[src[valid]], right_ids[valid]))
            else:
                kept: Int64[np.ndarray, "matches"] = np.flatnonzero(row >= 0)
                matches = np.column_stack((kept, row[kept]))
            ready.append(PairToVerify(pair, matches, cache.pixels[pair[0]], cache.pixels[pair[1]]))
        yield ready


@torch.inference_mode()
def match_resident(
    path: Path,
    pairs: list[ImagePair],
    options: MatchingOptions,
    frames: FrameSource | None,
    feature_cache: ResidentFeatureCache | None = None,
    *,
    gpu_budget_bytes: int | None = None,
) -> MatchReport:
    """Match once per pair and stream guided and LightGlue+ results through bounded GPU LRU caches."""
    started: float = time.perf_counter()
    if not path.is_file():
        raise FileNotFoundError(path)
    if not pairs:
        return MatchReport(device="cuda")
    require_no_geometries(path, pairs)
    if options.image_dir is None:
        raise ValueError("Pose guidance requires image_dir with frames_meta.json")
    keyframes: dict[int, KeyframeMeta] = read_frames_meta(options.image_dir / FRAMES_META_NAME).keyframe_by_id()
    poses: dict[int, pycolmap.Rigid3d] = {k: frame.world_T_cam for k, frame in keyframes.items()}
    guided: list[ImagePair] = []
    high: list[ImagePair] = []
    for i, j in pairs:
        rot = (poses[j].inverse() * poses[i]).rotation.matrix()
        (high if abs(math.degrees(math.atan2(rot[1, 0], rot[0, 0]))) > ROLL_THRESHOLD_DEG else guided).append((i, j))
    flex, learned = select_revisit_anchors(high, keyframes)
    print(f"colsfm.matching: {len(guided)} guided, {len(learned)} LightGlue+, {len(flex)} FlexGlue")
    stats: dict[ImagePair, PairMatchStats] = {}
    if guided or learned:
        with pycolmap.Database.open(path) as database:
            cameras, sizes = verifier_inputs(database)
            with ChunkedVerifier(cameras, verification_options(options), spatial_cap(options, sizes), options.verify) as verifier:
                if guided:
                    guided_ids: list[int] = sorted({image for pair in guided for image in pair})
                    release_cuda_cache()
                    guided_cache: GpuFeatureCache = open_feature_cache(
                        "guided", path, guided_ids, cameras, feature_cache, database=database, budget_bytes=gpu_budget_bytes
                    )
                    for finished in verifier.verified(match_chunks(guided, guided_cache, options, poses, None)):
                        write_and_count(database, finished, stats, write_matches=True)
                    del guided_cache
                    release_cuda_cache()
                if learned:
                    learned_ids: list[int] = sorted({image for pair in learned for image in pair})
                    with batched_runtime() as runtime:
                        release_cuda_cache()
                        learned_cache: GpuFeatureCache = open_feature_cache(
                            "lightglue", path, learned_ids, cameras, feature_cache, database=database, budget_bytes=gpu_budget_bytes
                        )
                        for finished in verifier.verified(match_chunks(learned, learned_cache, options, poses, runtime)):
                            write_and_count(database, finished, stats, write_matches=True)
                        del learned_cache
                    release_cuda_cache()
    if feature_cache is not None and not feature_cache.retain_for_loops:
        feature_cache.images.clear()
    release_cuda_cache()
    if flex:
        from colsfm.flexglue_trt import match_pairs_flexglue

        stats.update(match_pairs_flexglue(path, flex, options, frames).pair_stats)
    report: MatchReport = MatchReport(pair_stats=stats, device="cuda", elapsed_seconds=time.perf_counter() - started)
    print(f"colsfm.matching[{options.backend}]: {report.summary()}")
    return report
