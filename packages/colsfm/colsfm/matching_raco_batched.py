"""Hybrid GPU-resident matcher: pose-guided MNN for low roll, FlexGlue anchors and batched LightGlue+ for high roll."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Final

import numpy as np
import pycolmap
import torch
from jaxtyping import Bool, Float, Float16, Float32, Int32, Int64
from torch import Tensor
from trtkit.tensorrt_runtime import TensorRtDynamicRuntime

from colsfm.database import Descriptors, ImagePair, Keypoints, MatchIndices, read_descriptors_from_database, read_keypoints_batch
from colsfm.features import BLOB_MAX_KEYPOINTS, ResidentFeatureCache
from colsfm.frame_manifest import FrameSource
from colsfm.frames_meta import FRAMES_META_NAME, KeyframeMeta, read_frames_meta
from colsfm.inference import release_cuda_cache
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


@dataclass(frozen=True, slots=True)
class ResidentFeatures:
    pixels: dict[int, Keypoints]
    rows: dict[int, int]
    descriptors: Float16[Tensor, "images n 128"]
    points: Float32[Tensor, "images n 2"] | None
    rays: Float32[Tensor, "images n 3"] | None
    counts: Int64[Tensor, "images"]


def load_features(
    path: Path,
    ids: list[int],
    cameras: dict[int, pycolmap.Camera],
    need_rays: bool,
    feature_cache: ResidentFeatureCache | None = None,
    *,
    need_points: bool = True,
) -> ResidentFeatures:
    """Upload each image once, sizing tensors to the batch's actual keypoint max and skipping unused modalities."""
    pixels: dict[int, Keypoints] = (
        read_keypoints_batch(path, ids) if feature_cache is None else {i: feature_cache.images[i].keypoints_xy for i in ids}
    )
    descriptors: dict[int, Descriptors] = read_descriptors_from_database(path, ids) if feature_cache is None else {}
    rows: dict[int, int] = {image: i for i, image in enumerate(ids)}
    max_n: int = max((len(pixels[image]) for image in ids), default=0)
    if max_n > BLOB_MAX_KEYPOINTS:
        raise ValueError(f"Expected up to {BLOB_MAX_KEYPOINTS} RaCo features per image, got {max_n}")
    width: int = max(max_n, 1)
    points_np: Float32[np.ndarray, "images n 2"] | None = np.zeros((len(ids), width, 2), np.float32) if need_points else None
    rays_np: Float32[np.ndarray, "images n 3"] | None = np.zeros((len(ids), width, 3), np.float32) if need_rays else None
    features: Float16[Tensor, "images n 128"] = torch.zeros((len(ids), width, ALIKED_DESCRIPTOR_DIM), device="cuda", dtype=torch.float16)
    for idx, image in enumerate(ids):
        n: int = len(pixels[image])
        if feature_cache is None and descriptors[image].shape != (n, ALIKED_DESCRIPTOR_DIM):
            raise ValueError(f"Expected ({n}, {ALIKED_DESCRIPTOR_DIM}) RaCo descriptors for image {image}")
        camera: pycolmap.Camera = cameras[image]
        if feature_cache is None:
            features[idx, :n] = torch.nn.functional.normalize(torch.from_numpy(descriptors.pop(image)).cuda(), dim=-1)
        else:
            features[idx, :n] = feature_cache.images[image].descriptors_fp16
        if points_np is not None and n:
            points_np[idx, :n] = normalize_keypoints_raco(pixels[image], camera.width, camera.height)[0]
        if rays_np is not None and n:
            rays_np[idx, :n] = bearings_of(camera, pixels[image].astype(np.float64))
    return ResidentFeatures(
        pixels,
        rows,
        features,
        None if points_np is None else torch.from_numpy(points_np).cuda(),
        None if rays_np is None else torch.from_numpy(rays_np).cuda(),
        torch.tensor([len(pixels[i]) for i in ids], device="cuda"),
    )


def match_chunks(
    pairs: list[ImagePair],
    features: ResidentFeatures,
    options: MatchingOptions,
    poses: dict[int, pycolmap.Rigid3d],
    runtime: TensorRtDynamicRuntime | None,
    feature_cache: ResidentFeatureCache | None = None,
) -> Iterator[list[PairToVerify]]:
    """Download one verifier chunk at a time, keeping both descriptor gathers on device."""
    if not pairs:
        return
    indices: Int64[Tensor, "pairs 2"] = torch.tensor([(features.rows[i], features.rows[j]) for i, j in pairs], device="cuda")
    descriptors: Float16[Tensor, "images n 128"] = features.descriptors
    points: Float32[Tensor, "images n 2"] | None = features.points
    order: dict[int, Int64[np.ndarray, "n"]] = {}
    transforms: Float32[Tensor, "pairs 3 4"] | None = None
    if runtime is not None:
        if points is None:
            raise ValueError("Batched LightGlue+ matching requires normalized keypoint coordinates")
        needed_images: set[int] = {image for pair in pairs for image in pair}
        gather: Int64[np.ndarray, "images k"] = np.zeros((len(features.rows), HIGH_ROLL_TOP_K), np.int64)
        for image in needed_images:
            row_index: int = features.rows[image]
            selected: Int64[np.ndarray, "kept"] = (
                np.argsort(-feature_cache.images[image].scores, kind="stable")[:HIGH_ROLL_TOP_K].astype(np.int64, copy=False)
                if feature_cache is not None
                else np.arange(min(HIGH_ROLL_TOP_K, len(features.pixels[image])), dtype=np.int64)
            )
            order[image] = selected
            gather[row_index, : len(selected)] = selected
        ranks: Int64[Tensor, "images k"] = torch.from_numpy(gather).cuda()
        padding: Bool[Tensor, "images k"] = torch.arange(HIGH_ROLL_TOP_K, device="cuda")[None] >= features.counts[:, None]
        descriptors = descriptors.gather(1, ranks[..., None].expand(-1, -1, ALIKED_DESCRIPTOR_DIM)).masked_fill_(padding[..., None], 0)
        points = points.gather(1, ranks[..., None].expand(-1, -1, 2)).masked_fill_(padding[..., None], 0)
    else:
        if features.rays is None:
            raise ValueError("Pose-guided matching requires camera rays")
        transforms = torch.tensor(np.stack([(poses[j].inverse() * poses[i]).matrix() for i, j in pairs]), device="cuda", dtype=torch.float32)
    batch_size: int = 64 if runtime is None else 16
    stride: int = options.verify.verify_chunk_pairs

    def enqueue(start: int) -> tuple[list[ImagePair], Int32[Tensor, "b n"] | Int64[Tensor, "b n"], torch.cuda.Event]:
        chunk: list[ImagePair] = pairs[start : start + stride]
        results: list[Int64[Tensor, "b n"] | Int32[Tensor, "b n"]] = []
        for offset in range(start, start + len(chunk), batch_size):
            end: int = min(offset + batch_size, start + len(chunk))
            left, right = indices[offset:end].unbind(1)
            first, second = descriptors.index_select(0, left), descriptors.index_select(0, right)
            if runtime is None:
                assert transforms is not None and features.rays is not None
                relative: Float32[Tensor, "b 3 4"] = transforms[offset:end]
                similarity: Float16[Tensor, "b n m"] = first @ second.transpose(1, 2)
                similarity.masked_fill_(~epipolar_mask(features.rays[left], features.rays[right], relative[:, :, :3], relative[:, :, 3]), -torch.inf)
                results.append(mutual_matches(similarity))
            else:
                assert points is not None
                outputs: dict[str, Tensor] = runtime({"desc0": first, "desc1": second, "kpts0": points[left], "kpts1": points[right]})
                source: Int32[Tensor, "b n"] = outputs["source"]
                accepted: Bool[Tensor, "b n"] = (
                    (outputs["scores"] > options.tensorrt_min_score)
                    & (source < features.counts[left, None])
                    & (torch.arange(source.shape[1], device="cuda") < features.counts[right, None])
                )
                results.append(torch.where(accepted, source, -1))
        result: Int32[Tensor, "b n"] | Int64[Tensor, "b n"] = torch.cat(results)
        host: Int32[Tensor, "b n"] | Int64[Tensor, "b n"] = torch.empty_like(result, device="cpu", pin_memory=True)
        host.copy_(result, non_blocking=True)
        ready: torch.cuda.Event = torch.cuda.Event()
        ready.record()
        return chunk, host, ready

    # Submit the next chunk before waiting for this one so verification and SQLite writes overlap GPU work.
    pending = enqueue(0)
    for start in range(0, len(pairs), stride):
        chunk, host, ready_event = pending
        if start + stride < len(pairs):
            pending = enqueue(start + stride)
        ready_event.synchronize()
        ready: list[PairToVerify] = []
        for pair, row in zip(chunk, host.numpy(), strict=True):
            if order:
                left_ids, right_ids = order[pair[0]], order[pair[1]]
                src = row[: len(right_ids)]
                valid = (src >= 0) & (src < len(left_ids))
                matches: MatchIndices = np.column_stack((left_ids[src[valid]], right_ids[valid]))
            else:
                kept: Int64[np.ndarray, "matches"] = np.flatnonzero(row >= 0)
                matches = np.column_stack((kept, row[kept]))
            ready.append(PairToVerify(pair, matches, features.pixels[pair[0]], features.pixels[pair[1]]))
        yield ready


@torch.inference_mode()
def match_resident(
    path: Path, pairs: list[ImagePair], options: MatchingOptions, frames: FrameSource | None, feature_cache: ResidentFeatureCache | None = None
) -> MatchReport:
    """Match once per pair and stream guided and LightGlue+ results through the same verifier."""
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
        ids: list[int] = sorted({image for pair in guided + learned for image in pair})
        with pycolmap.Database.open(path) as database:
            cameras, sizes = verifier_inputs(database)
            features: ResidentFeatures = load_features(path, ids, cameras, bool(guided), feature_cache, need_points=bool(learned))
            with ChunkedVerifier(cameras, verification_options(options), spatial_cap(options, sizes), options.verify) as verifier:
                for group, use_engine in ((guided, False), (learned, True)):
                    if not group:
                        continue
                    with batched_runtime() if use_engine else nullcontext() as runtime:
                        for finished in verifier.verified(match_chunks(group, features, options, poses, runtime, feature_cache)):
                            write_and_count(database, finished, stats, write_matches=True)
        del features
    if feature_cache is not None and not feature_cache.retain_for_loops:
        feature_cache.images.clear()
    release_cuda_cache()
    if flex:
        from colsfm.flexglue_trt import match_pairs_flexglue

        stats.update(match_pairs_flexglue(path, flex, options, frames).pair_stats)
    report: MatchReport = MatchReport(pair_stats=stats, device="cuda", elapsed_seconds=time.perf_counter() - started)
    print(f"colsfm.matching[{options.backend}]: {report.summary()}")
    return report
