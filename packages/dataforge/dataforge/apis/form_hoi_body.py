"""``dataforge-form-hoi-body``: write the ``soma`` and ``mhr`` layers of FORM-HOI episodes, with their alignment numbers.

Runs in the ``dataforge-soma-x`` environment (py-soma-x, CUDA torch). For each extracted episode
(``<episodes_root>/<sequence_id>/``, read by ``datasets.form_hoi_source``) it poses both releases
(``dataforge.form_hoi_forward``), measures how they agree with each other and with the human masks
(``dataforge.form_hoi_alignment``), and writes ``<output_root>/soma/<recording_id>.rrd`` and
``<output_root>/mhr/<recording_id>.rrd`` (``datasets.form_hoi_body``) with the numbers as layer properties. It prints the
alignment table, the layer bytes per frame, the seconds per segment and the peak GPU memory of each model.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import rerun as rr
import torch
from jaxtyping import Bool, Float64, Int64
from numpy import ndarray
from simplecv.data.skeleton.mhr70 import MHR70_LINKS, MHR70_NAMES
from simplecv.run_record import RunStart, start_run, write_run_record

from dataforge import form_hoi_alignment as align
from dataforge import paths, writing
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.datasets.form_hoi_body import (
    MHR_LAYER,
    MHR_LOD,
    SOMA_LAYER,
    SOMA_LOD,
    BodyModel,
    BodyTrack,
    MhrLod,
    SomaLod,
    log_body,
    read_mhr_params,
    read_soma_params,
)
from dataforge.datasets.form_hoi_source import FormHoiCamera, FormHoiEpisode, read_episode
from dataforge.form_hoi_forward import mhr_track, soma_track, soma_x_assets
from dataforge.identity import SequenceIdentity

DATASET: str = "form-hoi"
"""Dataset name of the recording ids (``form-hoi__<sequence_id>``)."""
LAYERS: dict[BodyModel, str] = {"soma": SOMA_LAYER, "mhr": MHR_LAYER}
"""Layer of each model."""


@dataclass
class Config:
    """Write the ``soma`` and ``mhr`` layers of extracted FORM-HOI episodes."""

    episodes_root: Path = field(default_factory=lambda: paths.raw_root() / DATASET)
    """Directory of extracted episodes, one ``<sequence_id>/`` each."""
    sequences: tuple[str, ...] | None = None
    """Sequence ids to write; None writes every episode under ``episodes_root``."""
    output_root: Path = field(default_factory=paths.output_root)
    """The converted tree: writes ``soma/`` and ``mhr/``."""
    force: bool = False
    """Write a new version of layers that already exist (``paths.write_target``)."""
    soma_lod: SomaLod = SOMA_LOD
    """SOMA's level of detail."""
    mhr_lod: MhrLod = MHR_LOD
    """MHR's level of detail."""
    device: Literal["cuda", "cpu"] = "cuda"
    """Where both forwards run."""
    assets: Path | None = None
    """Local SOMA-X directory; None takes the pinned snapshot."""
    alignment_stride: int = 3
    """Measure alignment on every n-th frame (3: 10 Hz). The layers keep every frame."""


@dataclass(frozen=True, slots=True)
class ViewAgreement:
    """One model against the human mask of one view, on the measured frames."""

    iou: Float64[ndarray, "k"]
    """IoU per measured frame."""
    boundary_px: Float64[ndarray, "k"]
    """Symmetric mean boundary distance per measured frame, pixels."""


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


def measure(episode: FormHoiEpisode, tracks: dict[BodyModel, BodyTrack], stride: int) -> Alignment:
    """SOMA vs MHR and each model vs each view's human mask on every ``stride``-th frame."""
    frames: Int64[ndarray, "k"] = np.arange(0, episode.count, stride)
    soma, mhr = tracks["soma"], tracks["mhr"]
    pairs: tuple[list[int], list[int]] = align.joint_pairs_index(soma.joint_names, mhr.joint_names)
    joint_mm: Float64[ndarray, "k p"] = align.joint_distances_mm(soma.joints[frames], mhr.joints[frames], pairs)
    offset: Float64[ndarray, "k p 3"] = soma.joints[frames][:, pairs[0]].astype(np.float64) - mhr.joints[frames][:, pairs[1]]
    surface_mm: list[Float64[ndarray, "n"]] = [align.surface_distance_mm(soma.vertices[i], soma.faces, mhr.vertices[i], mhr.faces) for i in frames]
    views: dict[tuple[BodyModel, str], ViewAgreement] = {}
    measured: set[int] = set(frames.tolist())
    camera: FormHoiCamera
    for camera in episode.cameras:
        scores: dict[BodyModel, list[align.MaskAgreement]] = {"soma": [], "mhr": []}
        size_wh: tuple[int, int] = (camera.width, camera.height)
        for index, mask in enumerate(align.human_masks(episode.human_mask_path(camera.view), size_wh)):
            if index not in measured:
                continue
            for model, track in tracks.items():
                rendered: Bool[ndarray, "h w"] = align.silhouette(track.vertices[index], track.faces, camera.K, camera.cam_T_world, size_wh)
                scores[model].append(align.mask_agreement(rendered, mask))
        for model, agreements in scores.items():
            if len(agreements) != len(frames):
                raise ValueError(f"{episode.human_mask_path(camera.view)}: {len(agreements)} measured masks for {len(frames)} frames")
            views[(model, camera.view)] = ViewAgreement(np.array([a.iou for a in agreements]), np.array([a.boundary_px for a in agreements]))
    return Alignment(frames, episode.failure_mask()[frames], joint_mm, offset.reshape(-1, 3).mean(axis=0) * 1000.0, surface_mm, views)


def summary_fields(prefix: str, summary: align.Summary) -> dict[str, float | int]:
    """``<prefix>_{mean,median,p95,max,count}``."""
    return {f"{prefix}_mean": summary.mean, f"{prefix}_median": summary.median, f"{prefix}_p95": summary.p95, f"{prefix}_max": summary.max, f"{prefix}_count": summary.count}


def alignment_fields(model: BodyModel, alignment: Alignment, tracks: dict[BodyModel, BodyTrack]) -> dict[str, float | int | str]:
    """The layer properties of one model: SOMA-MHR numbers, then this model's mask numbers per view, each on the frames
    outside the failure segments and, separately (``failed_`` prefix), inside them."""
    fields: dict[str, float | int | str] = {
        "model": model,
        "lod": tracks[model].lod,
        "num_vertices": tracks[model].vertices.shape[1],
        "num_faces": len(tracks[model].faces),
        "alignment_stride": int(alignment.frames[1] - alignment.frames[0]) if len(alignment.frames) > 1 else 1,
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


def timed_forward(build: Callable[[], BodyTrack], device: str) -> tuple[BodyTrack, float, float]:
    """A forward, its seconds and its peak GPU memory (MB; 0 on the CPU)."""
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started: float = time.perf_counter()
    track: BodyTrack = build()
    seconds: float = time.perf_counter() - started
    return track, seconds, torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else 0.0


def write_layers(config: Config, run: RunStart, episode: FormHoiEpisode, targets: dict[BodyModel, Path], assets: Path) -> None:
    """Pose, measure and write one episode's two layers."""
    identity: SequenceIdentity = SequenceIdentity(DATASET, (episode.sequence_id,))
    started: float = time.perf_counter()
    soma, soma_s, soma_mb = timed_forward(lambda: soma_track(read_soma_params(episode.soma_params_path), assets=assets, lod=config.soma_lod, device=config.device), config.device)
    mhr, mhr_s, mhr_mb = timed_forward(
        lambda: mhr_track(
            read_mhr_params(episode.mhr_params_path), assets=assets, lod=config.mhr_lod, device=config.device, joint_names=MHR70_NAMES, links=MHR70_LINKS
        ),
        config.device,
    )
    tracks: dict[BodyModel, BodyTrack] = {"soma": soma, "mhr": mhr}
    measured: float = time.perf_counter()
    alignment: Alignment = measure(episode, tracks, config.alignment_stride)
    measure_s: float = time.perf_counter() - measured
    for model, track in tracks.items():
        targets[model].parent.mkdir(parents=True, exist_ok=True)
        with writing.atomic_recording(targets[model], recording_id=identity.recording_id, send_properties=False) as recording:
            log_body(recording, track, times_ns=episode.times_ns, frame_indices=np.arange(episode.count, dtype=np.int64), valid=episode.pose_valid)
            recording.send_property(LAYERS[model], rr.AnyValues(**alignment_fields(model, alignment, tracks)))  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones
            write_run_record(recording, run.finish(LAYERS[model], identity.recording_id))
    total_s: float = time.perf_counter() - started
    print_table(identity, alignment)
    for model, seconds, peak in (("soma", soma_s, soma_mb), ("mhr", mhr_s, mhr_mb)):
        size: int = targets[model].stat().st_size
        print(f"    {model:4s} layer {size / 1e6:.1f} MB = {size / episode.count / 1e3:.1f} KB/frame; forward {seconds:.2f} s, peak GPU {peak:.0f} MB")
    print(f"    alignment {measure_s:.1f} s; segment total {total_s:.1f} s for {episode.count} frames")


def main(config: Config) -> None:
    """Write both layers of every selected episode that has none yet (or a new version of each with ``force``)."""
    if config.alignment_stride < 1:
        raise ValueError(f"alignment_stride must be positive, got {config.alignment_stride}")
    sequences: list[str] = list(config.sequences) if config.sequences is not None else sorted(d.name for d in config.episodes_root.iterdir() if d.is_dir())
    assets: Path = soma_x_assets(config.assets)
    run: RunStart = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    print(f"dataforge-form-hoi-body: {len(sequences)} episode(s) under {config.episodes_root} -> {config.output_root}")
    for sequence in sequences:
        identity: SequenceIdentity = SequenceIdentity(DATASET, (sequence,))
        targets: dict[BodyModel, Path] = {
            model: paths.write_target(paths.rrd_path(config.output_root, layer=layer, identity=identity), force=config.force) for model, layer in LAYERS.items()
        }
        if all(target.is_file() for target in targets.values()):
            print(f"  {identity.recording_id}: both layers exist, skipped")
            continue
        write_layers(config, run, read_episode(config.episodes_root / sequence), targets, assets)
