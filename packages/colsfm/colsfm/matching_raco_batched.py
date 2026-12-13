"""LightGlue+ over batches of GPU-resident RaCo features."""

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pycolmap
import torch
from jaxtyping import Bool, Float16, Float32, Int32, Int64
from torch import Tensor
from trtkit.tensorrt_runtime import TensorRtDynamicRuntime

from colsfm import MODEL_DIR
from colsfm.database import Descriptors, ImagePair, Keypoints, MatchIndices, read_descriptors_from_database, read_keypoints_batch
from colsfm.frame_manifest import FrameSource
from colsfm.frames_meta import FRAMES_META_NAME, read_frames_meta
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
from colsfm.matching_guided import epipolar_mask, mutual_matches, split_pairs
from colsfm.matching_trt import normalize_keypoints_raco
from colsfm.tensorrt_runtime import ShapeProfile, resolve_engine
from colsfm.verification import ChunkedVerifier, PairToVerify


def batched_runtime() -> TensorRtDynamicRuntime:
    """Build the fixed 2048-point profile once per machine."""

    graph: Path = MODEL_DIR / "raco-lightglue-batched-fp16-v1.onnx"
    if not graph.exists():
        from simplecv.catalog_layers import atomic_write

        from colsfm.raco_export import ExportConfig, export_batched_matcher

        with atomic_write(graph) as staged, torch.inference_mode(False):
            export_batched_matcher(ExportConfig(), staged)
    profiles: dict[str, ShapeProfile] = {
        name: ((1, 2048, d), (16, 2048, d), (32, 2048, d)) for name, d in (("kpts0", 2), ("kpts1", 2), ("desc0", 128), ("desc1", 128))
    }
    return TensorRtDynamicRuntime(resolve_engine(graph, profiles), direct_binding=True)


@dataclass(frozen=True, slots=True)
class ResidentFeatures:
    pixels: dict[int, Keypoints]
    """Original unpadded keypoints for COLMAP verification."""
    rows: dict[int, int]
    """Compact row for each sparse image ID."""
    descriptors: Float16[Tensor, "images n 128"]
    """Unit length descriptors with zero padding."""
    points: Float32[Tensor, "images n 2"]
    """LightGlue+ coordinates before long-edge scaling."""
    rays: Float32[Tensor, "images n 3"]
    """Unit bearings in the optical frame."""
    counts: Int64[Tensor, "images"]
    """Number of unpadded features per image."""


def load_features(path: Path, ids: list[int], cameras: dict[int, pycolmap.Camera], guided: bool) -> ResidentFeatures:
    """Upload each image once, with bounded scratch space for descriptor normalization."""
    pixels: dict[int, Keypoints] = read_keypoints_batch(path, ids)
    descriptors: dict[int, Descriptors] = read_descriptors_from_database(path, ids)
    rows: dict[int, int] = {image: i for i, image in enumerate(ids)}
    points: Float32[np.ndarray, "images 2048 2"] = np.zeros((len(ids), 2048, 2), np.float32)
    rays: Float32[np.ndarray, "images 2048 3"] = np.zeros((len(ids), 2048, 3), np.float32)
    features: Float16[Tensor, "images 2048 128"] = torch.empty((len(ids), 2048, 128), device="cuda", dtype=torch.float16)
    for start in range(0, len(ids), 64):
        group: list[int] = ids[start : start + 64]
        block: Float32[np.ndarray, "b 2048 128"] = np.zeros((len(group), 2048, 128), np.float32)
        for k, image in enumerate(group):
            n: int = len(pixels[image])
            if n > 2048 or descriptors[image].shape != (n, 128):
                raise ValueError(f"Expected up to 2048 RaCo features for image {image}")
            camera: pycolmap.Camera = cameras[image]
            block[k, :n] = descriptors.pop(image)
            points[start + k, :n] = normalize_keypoints_raco(pixels[image], camera.width, camera.height)[0]
            if guided and n:
                rays[start + k, :n] = bearings_of(camera, pixels[image].astype(np.float64))
        features[start : start + len(group)] = torch.nn.functional.normalize(torch.from_numpy(block).cuda(), dim=-1)
    return ResidentFeatures(
        pixels,
        rows,
        features,
        torch.from_numpy(points).cuda(),
        torch.from_numpy(rays).cuda(),
        torch.tensor([len(pixels[i]) for i in ids], device="cuda"),
    )


def match_chunks(
    pairs: list[ImagePair],
    features: ResidentFeatures,
    options: MatchingOptions,
    poses: dict[int, pycolmap.Rigid3d],
    runtime: TensorRtDynamicRuntime | None,
) -> Iterator[list[PairToVerify]]:
    """Download one verifier chunk at a time, keeping both descriptor gathers on device."""
    if not pairs:
        return
    indices: Int64[Tensor, "pairs 2"] = torch.tensor([(features.rows[i], features.rows[j]) for i, j in pairs], device="cuda")
    transforms: Float32[Tensor, "pairs 3 4"] | None = None
    if runtime is None:
        transforms = torch.tensor(np.stack([(poses[j].inverse() * poses[i]).matrix() for i, j in pairs]), device="cuda", dtype=torch.float32)
    for start in range(0, len(pairs), options.verify.verify_chunk_pairs):
        chunk: list[ImagePair] = pairs[start : start + options.verify.verify_chunk_pairs]
        results: list[Int64[Tensor, "b n"] | Int32[Tensor, "b n"]] = []
        for offset in range(start, start + len(chunk), 16):
            end: int = min(offset + 16, start + len(chunk))
            left, right = indices[offset:end].unbind(1)
            first: Float16[Tensor, "b n 128"] = features.descriptors.index_select(0, left)
            second: Float16[Tensor, "b n 128"] = features.descriptors.index_select(0, right)
            if runtime is None:
                assert transforms is not None
                relative: Float32[Tensor, "b 3 4"] = transforms[offset:end]
                mask: Bool[Tensor, "b n m"] = epipolar_mask(
                    features.rays[left], features.rays[right], relative[:, :, :3], relative[:, :, 3], options.guided.tolerance_deg
                )
                similarity: Float16[Tensor, "b n m"] = first @ second.transpose(1, 2)
                similarity.masked_fill_(~mask, -torch.inf)
                results.append(mutual_matches(similarity, options.guided.ratio, options.guided.min_cosine))
            else:
                outputs: dict[str, Tensor] = runtime(
                    {"desc0": first, "desc1": second, "kpts0": features.points[left], "kpts1": features.points[right]}
                )
                source: Int32[Tensor, "b n"] = outputs["source"]
                accepted: Bool[Tensor, "b n"] = (outputs["scores"] > options.tensorrt_min_score) & (source < features.counts[left, None])
                accepted &= torch.arange(source.shape[1], device="cuda") < features.counts[right, None]
                results.append(torch.where(accepted, source, -1))
        downloaded: Int32[np.ndarray, "pairs n"] | Int64[np.ndarray, "pairs n"] = torch.cat(results).cpu().numpy()
        ready: list[PairToVerify] = []
        for pair, row in zip(chunk, downloaded, strict=True):
            kept: Int64[np.ndarray, "matches"] = np.flatnonzero(row >= 0)
            matches: MatchIndices = np.column_stack((kept, row[kept]) if runtime is None else (row[kept], kept))
            ready.append(PairToVerify(pair, matches, features.pixels[pair[0]], features.pixels[pair[1]]))
        yield ready


@torch.inference_mode()
def match_resident(path: Path, pairs: list[ImagePair], options: MatchingOptions, frames: FrameSource | None) -> MatchReport:
    """Match once per pair and stream both kinds of result through the same verifier."""
    started: float = time.perf_counter()
    if not path.is_file():
        raise FileNotFoundError(path)
    if not pairs:
        return MatchReport(device="cuda")
    require_no_geometries(path, pairs)
    poses: dict[int, pycolmap.Rigid3d] = {}
    guided: list[ImagePair] = []
    learned: list[ImagePair] = []
    flex: list[ImagePair] = []
    if options.backend == "raco_batched":
        learned = pairs
    else:
        if options.image_dir is None:
            raise ValueError("Pose guidance requires image_dir with frames_meta.json")
        poses = {frame.keyframe_id: frame.world_T_cam for frame in read_frames_meta(options.image_dir / FRAMES_META_NAME).keyframes}
        guided = pairs
        if options.backend == "hybrid":
            guided, high = split_pairs(pairs, poses, options.guided.roll_threshold_deg)
            if options.guided.high_roll_backend == "flexglue":
                flex = high
            else:
                learned = high
    print(f"colsfm.matching: {len(guided)} guided, {len(learned)} LightGlue+, {len(flex)} FlexGlue")
    stats: dict[ImagePair, PairMatchStats] = {}
    if flex:
        from colsfm.flexglue_trt import match_pairs_flexglue

        stats.update(match_pairs_flexglue(path, flex, options, frames).pair_stats)
    if guided or learned:
        ids: list[int] = sorted({image for pair in guided + learned for image in pair})
        with pycolmap.Database.open(path) as database:
            cameras, sizes = verifier_inputs(database)
            features: ResidentFeatures = load_features(path, ids, cameras, bool(guided))
            with ChunkedVerifier(cameras, verification_options(options), spatial_cap(options, sizes), options.verify) as verifier:
                for group, use_engine in ((guided, False), (learned, True)):
                    if not group:
                        continue
                    runtime: TensorRtDynamicRuntime | None = batched_runtime() if use_engine else None
                    for finished in verifier.verified(match_chunks(group, features, options, poses, runtime)):
                        write_and_count(database, finished, stats, write_matches=True)
    report: MatchReport = MatchReport(pair_stats=stats, device="cuda", elapsed_seconds=time.perf_counter() - started)
    print(f"colsfm.matching[{options.backend}]: {report.summary()}")
    return report
