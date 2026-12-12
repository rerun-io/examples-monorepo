"""``dataforge-form-hoi-body``: write the ``soma`` layer of FORM-HOI episodes, with optional alignment numbers.

Runs in the ``dataforge-soma-x`` environment (py-soma-x, CUDA torch). For each extracted episode
(``<episodes_root>/<sequence_id>/``, read by ``datasets.form_hoi_source``) it poses SOMA (``dataforge.form_hoi_forward``),
optionally measures how it agrees with the release's MHR mesh and with the human masks (``dataforge.form_hoi_alignment``),
and writes ``<output_root>/soma/<recording_id>.rrd`` (``datasets.form_hoi_body``) with the numbers as layer properties.
``dataforge-convert`` writes the ``mhr`` layer (the release ships that mesh). It prints the alignment table, the layer
bytes per frame, the seconds per segment and the peak GPU memory.
"""

import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import rerun as rr
import torch
from jaxtyping import Bool, Float32, Float64, Int64
from numpy import ndarray
from simplecv.run_record import start_run

from dataforge import form_hoi_alignment as align
from dataforge import paths
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.form_hoi import FormHoiConfig, FormHoiDataset
from dataforge.datasets.form_hoi_body import (
    SOMA_LAYER,
    SOMA_LOD,
    BodyModel,
    BodyTrack,
    SomaLod,
    body_fields,
    log_body,
    mhr_track,
    read_mhr_mesh,
    read_mhr_params,
    read_soma_params,
)
from dataforge.datasets.form_hoi_depth import depth_m_from_pixels, iter_depth_pixels
from dataforge.datasets.form_hoi_masks import mask_frames
from dataforge.datasets.form_hoi_source import DEPTH_SCALE, FormHoiCamera, FormHoiEpisode, read_episode
from dataforge.form_hoi_forward import soma_track, soma_x_assets
from dataforge.identity import SequenceIdentity
from dataforge.timing import SequenceTimer


@dataclass
class Config:
    """Write the ``soma`` layer of extracted FORM-HOI episodes."""

    sequences: tuple[str, ...] | None = None
    """Episodes to write, named as every verb names them (a key, a recording id or a part); None writes every extracted
    episode under the raw root (``FormHoiConfig.root``) into the converted tree (``paths.output_root()``)."""
    force: bool = False
    """Write a new version of a layer that already exists (``paths.write_target``)."""
    soma_lod: SomaLod = SOMA_LOD
    """SOMA's level of detail."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Where the SOMA forward runs."""
    assets: Path | None = None
    """Local SOMA-X directory; None takes the pinned snapshot."""
    alignment_stride: int = 10
    """Measure alignment on every n-th frame (10: 3 Hz; stride 3 took 258 s on a 1,071-frame episode); 0 measures nothing
    (forwards only: the layers then carry ``alignment_measured=False`` and no alignment number). The layers keep every frame."""


@dataclass(frozen=True, slots=True)
class ViewAgreement:
    """One model against the human mask of one view, on the measured frames."""

    iou: Float64[ndarray, "k"]
    """IoU per measured frame."""
    boundary_px: Float64[ndarray, "k"]
    """Symmetric mean boundary distance per measured frame, pixels."""
    depth_mm: list[Float64[ndarray, "n"]]
    """Per measured frame: the signed distance of each depth point inside the human mask to the mesh surface
    (``align.signed_depth_residual_mm``; positive = depth behind the surface)."""
    depth_range_m: list[Float64[ndarray, "n"]]
    """Per measured frame: the camera distance of each of those depth points."""


@dataclass(frozen=True, slots=True)
class Alignment:
    """A segment's alignment numbers on its measured frames."""

    frames: Int64[ndarray, "k"]
    """Measured frame indices."""
    failed: Bool[ndarray, "k"]
    """Measured frames inside ``failure_segments.json``."""
    joint_mm: Float64[ndarray, "k p"]
    """SOMA-MHR distance per ``align.JOINT_PAIRS`` pair."""
    joint_offset_mm: Float64[ndarray, "3"]
    """Mean SOMA minus MHR joint position, world axes."""
    surface_mm: list[Float64[ndarray, "n"]]
    """Symmetric surface distances per measured frame."""
    views: dict[tuple[BodyModel, str], ViewAgreement]
    """Mask agreement per model and view."""


def measure_view(episode: FormHoiEpisode, tracks: dict[BodyModel, BodyTrack], camera: FormHoiCamera, frames: Int64[ndarray, "k"]) -> dict[BodyModel, ViewAgreement]:
    """Each model against one view's human mask and depth on the measured ``frames``."""
    measured: set[int] = set(frames.tolist())
    scores: dict[BodyModel, list[align.MaskAgreement]] = {"soma": [], "mhr": []}
    residuals: dict[BodyModel, list[Float64[ndarray, "n"]]] = {"soma": [], "mhr": []}
    ranges: list[Float64[ndarray, "n"]] = []
    size_wh: tuple[int, int] = (camera.width, camera.height)
    depth_wh: tuple[int, int] = (camera.width // DEPTH_SCALE, camera.height // DEPTH_SCALE)
    camera_world: Float64[ndarray, "3"] = camera.world_T_cam[:3, 3]
    streams = zip(mask_frames(episode.human_mask_path(camera.view), size_wh), iter_depth_pixels(episode.depth_video_path(camera.view)), strict=True)
    for index, (mask, codes) in enumerate(streams):
        if index not in measured:
            continue
        points: Float32[ndarray, "n 3"] = align.depth_points_world(
            depth_m_from_pixels(codes), align.depth_grid_mask(mask, depth_wh), camera.depth_K, camera.world_T_cam
        )
        ranges.append(np.linalg.norm(points.astype(np.float64) - camera_world, axis=1))
        for model, track in tracks.items():
            rendered: Bool[ndarray, "h w"] = align.silhouette(track.vertices[index], track.faces, camera.K, camera.cam_T_world, size_wh)
            scores[model].append(align.mask_agreement(rendered, mask))
            residuals[model].append(align.signed_depth_residual_mm(track.vertices[index], track.faces, points, camera_world))
    if len(ranges) != len(frames):
        raise ValueError(f"{episode.human_mask_path(camera.view)}: {len(ranges)} measured frames of {len(frames)}")
    return {
        model: ViewAgreement(np.array([a.iou for a in agreements]), np.array([a.boundary_px for a in agreements]), residuals[model], ranges)
        for model, agreements in scores.items()
    }


def measure(episode: FormHoiEpisode, tracks: dict[BodyModel, BodyTrack], stride: int) -> Alignment:
    """SOMA vs MHR, and each model vs each view's human mask and depth, on every ``stride``-th frame; one thread per view
    (mask and depth decoding and the KD-tree queries run outside the GIL)."""
    frames: Int64[ndarray, "k"] = np.arange(0, episode.count, stride)
    soma, mhr = tracks["soma"], tracks["mhr"]
    pairs: tuple[list[int], list[int]] = align.joint_pairs_index(soma.joint_names, mhr.joint_names)
    joint_mm: Float64[ndarray, "k p"] = align.joint_distances_mm(soma.joints[frames], mhr.joints[frames], pairs)
    offset: Float64[ndarray, "k p 3"] = soma.joints[frames][:, pairs[0]].astype(np.float64) - mhr.joints[frames][:, pairs[1]]
    with ThreadPoolExecutor(max_workers=len(episode.cameras)) as pool:
        per_view: list[Future[dict[BodyModel, ViewAgreement]]] = [pool.submit(measure_view, episode, tracks, camera, frames) for camera in episode.cameras]
        surface_mm: list[Float64[ndarray, "n"]] = [align.surface_distance_mm(soma.vertices[i], soma.faces, mhr.vertices[i], mhr.faces) for i in frames]
        views: dict[tuple[BodyModel, str], ViewAgreement] = {
            (model, camera.view): agreement for camera, future in zip(episode.cameras, per_view, strict=True) for model, agreement in future.result().items()
        }
    return Alignment(frames, episode.failure_mask()[frames], joint_mm, offset.reshape(-1, 3).mean(axis=0) * 1000.0, surface_mm, views)

RANGE_BINS_M: tuple[float, ...] = (0.0, 2.0, 3.0, 4.0, 5.0, float("inf"))
"""Camera-distance bins of the depth residual trend: a wrong depth decode shows as a signed bias that grows with distance."""


@dataclass(frozen=True, slots=True)
class DepthResidual:
    """One model's depth residuals in one view on a selection of frames."""

    signed_median_mm: float
    """Median signed residual (positive = depth behind the surface)."""
    abs_median_mm: float
    """Median absolute residual."""
    abs_p95_mm: float
    """95th percentile of the absolute residual."""
    count: int
    """Depth points."""
    range_median_m: float
    """Median camera distance of the points."""
    binned_signed_median_mm: tuple[float, ...]
    """Signed median per ``RANGE_BINS_M`` bin; NaN for an empty bin."""


def depth_residual(agreement: ViewAgreement, selected: Bool[ndarray, "k"]) -> DepthResidual:
    """Pool the selected frames' residuals of one model and view."""
    signed: Float64[ndarray, "n"] = np.concatenate([np.zeros(0), *(r for r, keep in zip(agreement.depth_mm, selected, strict=True) if keep)])
    distance: Float64[ndarray, "n"] = np.concatenate([np.zeros(0), *(r for r, keep in zip(agreement.depth_range_m, selected, strict=True) if keep)])
    if len(signed) == 0:
        return DepthResidual(float("nan"), float("nan"), float("nan"), 0, float("nan"), tuple(float("nan") for _ in RANGE_BINS_M[1:]))
    bins: list[float] = [
        float(np.median(signed[(distance >= low) & (distance < high)])) if ((distance >= low) & (distance < high)).any() else float("nan")
        for low, high in zip(RANGE_BINS_M[:-1], RANGE_BINS_M[1:], strict=True)
    ]
    absolute: Float64[ndarray, "n"] = np.abs(signed)
    return DepthResidual(
        float(np.median(signed)), float(np.median(absolute)), float(np.percentile(absolute, 95)), len(signed), float(np.median(distance)), tuple(bins)
    )


def summary_fields(prefix: str, summary: align.Summary) -> dict[str, float | int]:
    """``<prefix>_{mean,median,p95,max,count}``."""
    return {f"{prefix}_mean": summary.mean, f"{prefix}_median": summary.median, f"{prefix}_p95": summary.p95, f"{prefix}_max": summary.max, f"{prefix}_count": summary.count}


def layer_fields(track: BodyTrack, alignment: Alignment | None, stride: int) -> dict[str, float | int | str | bool]:
    """The layer properties of one model: what it is, whether alignment was measured, and when it was, the SOMA-MHR
    numbers, then this model's mask and depth numbers per view, each on the frames outside the failure segments and,
    separately (``failed_`` prefix), inside them. Unmeasured alignment writes no number at all: a 0 would read as perfect."""
    model: BodyModel = track.model
    fields: dict[str, float | int | str | bool] = body_fields(track) | {"alignment_measured": alignment is not None}
    if alignment is None:
        return fields
    fields |= {
        "alignment_stride": stride,
        "alignment_frames": len(alignment.frames),
        "alignment_failed_frames": int(alignment.failed.sum()),
        "joint_pairs": ";".join(f"{soma}={mhr}" for soma, mhr in align.JOINT_PAIRS),
        "soma_minus_mhr_joint_offset_mm_xyz": ",".join(f"{value:.1f}" for value in alignment.joint_offset_mm),
    }
    for label, selected in (("", ~alignment.failed), ("failed_", alignment.failed)):
        fields |= summary_fields(f"{label}soma_mhr_joint_mm", align.Summary.of(alignment.joint_mm[selected].reshape(-1)))
        surface: list[Float64[ndarray, "n"]] = [values for values, keep in zip(alignment.surface_mm, selected, strict=True) if keep]
        fields |= summary_fields(f"{label}soma_mhr_surface_mm", align.Summary.of(np.concatenate(surface) if surface else np.zeros(0)))
        for (owner, view), agreement in alignment.views.items():
            if owner == model:
                fields |= summary_fields(f"{label}mask_iou_{view}", align.Summary.of(agreement.iou[selected]))
                fields |= summary_fields(f"{label}mask_boundary_px_{view}", align.Summary.of(agreement.boundary_px[selected]))
                depth: DepthResidual = depth_residual(agreement, selected)
                fields |= {
                    f"{label}depth_signed_median_mm_{view}": depth.signed_median_mm,
                    f"{label}depth_abs_median_mm_{view}": depth.abs_median_mm,
                    f"{label}depth_abs_p95_mm_{view}": depth.abs_p95_mm,
                    f"{label}depth_points_{view}": depth.count,
                }
    return fields


def print_table(identity: SequenceIdentity, alignment: Alignment) -> None:
    """The segment's alignment table, outside the failure segments (and inside them when there are any)."""
    for label, selected in (("ok", ~alignment.failed), ("failed", alignment.failed)):
        if not selected.any():
            continue
        joints: align.Summary = align.Summary.of(alignment.joint_mm[selected].reshape(-1))
        surface: align.Summary = align.Summary.of(np.concatenate([v for v, keep in zip(alignment.surface_mm, selected, strict=True) if keep]))
        per_joint: Float64[ndarray, "p"] = np.nanmedian(alignment.joint_mm[selected], axis=0)
        worst: list[str] = [f"{align.JOINT_PAIRS[i][0]} {per_joint[i]:.0f}" for i in np.argsort(per_joint)[::-1][:3]]
        print(f"  {identity.recording_id} [{label}, {int(selected.sum())} frames]")
        print(f"    SOMA-MHR joints mm  mean {joints.mean:.1f} median {joints.median:.1f} p95 {joints.p95:.1f} max {joints.max:.1f}; worst (median): {', '.join(worst)}")
        print(f"    SOMA-MHR surface mm mean {surface.mean:.1f} median {surface.median:.1f} p95 {surface.p95:.1f} max {surface.max:.1f}")
        print(f"    mean SOMA-MHR joint offset mm (x, y, z): {', '.join(f'{v:.1f}' for v in alignment.joint_offset_mm)}")
        for (model, view), agreement in alignment.views.items():
            iou, edge = align.Summary.of(agreement.iou[selected]), align.Summary.of(agreement.boundary_px[selected])
            print(f"    {model:4s} {view:5s} mask IoU mean {iou.mean:.3f} median {iou.median:.3f}; boundary px mean {edge.mean:.1f} median {edge.median:.1f} p95 {edge.p95:.1f}")
        print(f"    depth residual (mm, + = depth behind mesh), points inside the eroded human mask; signed median per range bin {RANGE_BINS_M[1:-1]} m")
        for (model, view), agreement in alignment.views.items():
            depth: DepthResidual = depth_residual(agreement, selected)
            trend: str = " ".join("-" if np.isnan(v) else f"{v:+.0f}" for v in depth.binned_signed_median_mm)
            print(
                f"    {model:4s} {view:5s} signed median {depth.signed_median_mm:+6.1f} |median| {depth.abs_median_mm:5.1f} p95 {depth.abs_p95_mm:6.1f} "
                f"n {depth.count:7d} range {depth.range_median_m:.2f} m; by range: {trend}"
            )


def timed_forward(build: Callable[[], BodyTrack], device: str) -> tuple[BodyTrack, float, float]:
    """A forward, its seconds and its peak GPU memory (MB; 0 on the CPU)."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started: float = time.perf_counter()
    track: BodyTrack = build()
    seconds: float = time.perf_counter() - started
    return track, seconds, torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0


def write_soma(config: Config, dataset: FormHoiDataset, identity: SequenceIdentity, episode: FormHoiEpisode, target: Path, assets: Path) -> None:
    """Pose SOMA on one episode, optionally measure it against the release's MHR mesh and the masks, and write its layer."""
    started: float = time.perf_counter()
    soma, seconds, peak = timed_forward(
        lambda: soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device), config.device
    )
    measured: float = time.perf_counter()
    alignment: Alignment | None = None
    if config.alignment_stride > 0:
        shipped: BodyTrack = mhr_track(read_mhr_params(episode.mhr_params_path), read_mhr_mesh(episode.mhr_mesh_path))
        alignment = measure(episode, {"soma": soma, "mhr": shipped}, config.alignment_stride)
    measure_s: float = time.perf_counter() - measured
    with dataset.layer_recording(identity, SOMA_LAYER, target) as recording:
        log_body(recording, soma, times_ns=episode.times_ns, frame_indices=episode.frame_indices)
        recording.send_property(SOMA_LAYER, rr.AnyValues(**layer_fields(soma, alignment, config.alignment_stride)))  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones
    total_s: float = time.perf_counter() - started
    if alignment is not None:
        print_table(identity, alignment)
    size: int = target.stat().st_size
    print(f"    soma layer {size / 1e6:.1f} MB = {size / episode.count / 1e3:.1f} KB/frame; forward {seconds:.2f} s, peak GPU {peak:.0f} MB")
    print(f"    alignment {f'{measure_s:.1f} s' if alignment is not None else 'not measured'}; segment total {total_s:.1f} s for {episode.count} frames")


def main(config: Config) -> None:
    """Write the dataset's GPU layer (``soma``) of every selected episode that lacks it (or a new version with ``force``);
    an existing layer file is never rewritten in place, so a registered file keeps its bytes."""
    if config.alignment_stride < 0:
        raise ValueError(f"alignment_stride must be 0 (not measured) or positive, got {config.alignment_stride}")
    dataset: FormHoiDataset = FormHoiDataset(FormHoiConfig(sequences=config.sequences))
    dataset.run = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    episodes: list[tuple[SequenceIdentity, Path]] = dataset.selected()
    assets: Path = soma_x_assets(config.assets)
    print(f"dataforge-form-hoi-body: {len(episodes)} episode(s) under {dataset.config.root} -> {paths.output_root()}")
    for identity, source in episodes:
        targets, pending = dataset.pending_layers(identity, force=config.force, roots=[dataset.config.root])
        if SOMA_LAYER not in pending:
            print(f"  {identity.recording_id}: {SOMA_LAYER} exists, skipped")
            continue
        dataset.timer = SequenceTimer()
        write_soma(config, dataset, identity, read_episode(source), targets[SOMA_LAYER], assets)
