"""``dataforge-assemblyhands-x-soma``: write the ``soma`` layer of AssemblyHands-X sequences from their label files (GPU step).

Runs in the ``dataforge-soma-x`` environment. For each labelled sequence it poses SMPL-X, fits SOMA-X to it
(``dataforge.soma_body_fit``) and writes ``<output_root>/soma/<recording_id>.rrd``. A sequence whose layer is there and valid is
skipped, so a run that stopped goes on where it was, and a caller that shares the GPU takes its lock around one
``--sequences`` name at a time. Stage times go to ``<output_root>/timing/soma_x.jsonl``.
"""

import sys
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Literal

import torch
from simplecv.run_record import start_run

from dataforge import paths
from dataforge.datasets.assemblyhands_x import SOMA_PATH, AssemblyhandsXConfig, AssemblyhandsXDataset
from dataforge.datasets.assemblyhands_x_body import posed_batches
from dataforge.datasets.assemblyhands_x_layers import SOMA_LAYER
from dataforge.datasets.assemblyhands_x_source import SmplxLabels, read_labels
from dataforge.datasets.base import RUN_ENVIRONMENT
from dataforge.layer_validation import layer_problem
from dataforge.smplx_body import V1_1_NEUTRAL
from dataforge.soma_body import REGIONS, SomaBodyFit, log_soma_body
from dataforge.soma_body_fit import FIT_LOD, LOD, SmplxToSoma
from dataforge.soma_x import segment_record
from dataforge.timing import SequenceTimer, append_record

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@dataclass
class Config:
    """Fit SOMA-X bodies to the shipped SMPL-X labels and write their ``soma`` layer."""

    root: Path = field(default_factory=lambda: AssemblyhandsXConfig().root)
    """Raw root with the label files."""
    model_root: Path = field(default_factory=lambda: AssemblyhandsXConfig().model_root)
    """Holds ``smplx_v1_1/SMPLX_NEUTRAL.npz``."""
    parent_root: Path | None = None
    """Assembly101's converted tree, when it is not beside the output root."""
    sequences: tuple[str, ...] | None = None
    """Sequence names or recording ids; None takes every labelled sequence the parent has."""
    force: bool = False
    """Write a new version of a layer that is already there."""
    device: Literal["cuda", "cpu"] = "cuda"
    batch_rows: int = 64
    """Rows inverted at once; sets the memory the fit takes."""


def summary(fit: SomaBodyFit) -> str:
    """The errors of one sequence, mean/p95/max mm per region."""
    kinds = {"vertices (low, correspondence)": fit.vertex_stats, "surface (to the XLO mesh)": fit.xlo_surface_stats, "joints (offset removed)": fit.joint_stats}
    return "\n".join(
        f"    {name}: " + ", ".join(f"{region} {stats[region].mean:.1f}/{stats[region].p95:.1f}/{stats[region].max:.1f}" for region in REGIONS)
        for name, stats in kinds.items()
    )


def main(config: Config) -> None:
    """Fit every selected sequence without a valid ``soma`` layer; one that fails is recorded and named, the others go on.

    Raises:
        SystemExit: A sequence failed.
    """
    dataset: AssemblyhandsXDataset = AssemblyhandsXDataset(
        AssemblyhandsXConfig(root=config.root, model_root=config.model_root, parent_root=config.parent_root, sequences=config.sequences)
    )
    dataset.run = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    pairs = dataset.selected()
    print(f"{dataset.gpu_step}: {len(pairs)} sequence(s) under {config.root} -> {paths.output_root()}")
    fitter: SmplxToSoma | None = None
    failed: list[str] = []
    for identity, source in pairs:
        dataset.timer = timer = SequenceTimer()
        targets, pending = dataset.pending_layers(identity, force=config.force, roots=[config.root, *paths.NAS_RAW_ROOTS])
        target: Path = targets[SOMA_LAYER]
        error: str | None = None
        try:
            with timer.stage("read"):
                labels: SmplxLabels = read_labels(source.labels)
            check = partial(layer_problem, recording_id=identity.recording_id, spec=dataset.gpu_layer_specs[SOMA_LAYER], expected_frames=labels.frames)
            if SOMA_LAYER not in pending:
                if (problem := check(target)) is None:
                    print(f"  {identity.recording_id}: {SOMA_LAYER} exists, skipped")
                    continue
                print(f"  {identity.recording_id}: existing {SOMA_LAYER} unusable ({problem}), writing a new version")
                target = paths.write_target(paths.rrd_path(paths.output_root(), layer=SOMA_LAYER, identity=identity), force=True)
            if fitter is None:
                with timer.stage("setup"):
                    fitter = SmplxToSoma(V1_1_NEUTRAL.local(config.model_root), num_betas=len(labels.betas), device=config.device)
            if config.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            with timer.stage("fit"):
                fit: SomaBodyFit = fitter.fit(labels.betas, posed_batches(labels, config.model_root, batch_rows=config.batch_rows, device=config.device))
            peak_gb: float = torch.cuda.max_memory_reserved() / 1e9 if config.device == "cuda" else 0.0
            with timer.stage(f"write:{SOMA_LAYER}"), dataset.layer_recording(identity, SOMA_LAYER, target) as recording:
                log_soma_body(
                    recording, SOMA_PATH, fit=fit, skeleton=fitter.skeleton, times_ns=labels.times_ns, frame_indices=labels.frames, lod=LOD, fit_lod=FIT_LOD
                )
            if (problem := check(target)) is not None:
                raise RuntimeError(f"{target}: the written layer is not valid ({problem})")
            rows: int = len(labels.frames)
            print(
                f"  {identity.recording_id}: {rows} rows, pose + fit {timer.stage_s['fit']:.1f} s ({rows / timer.stage_s['fit']:.0f} rows/s), "
                f"peak {peak_gb:.1f} GB (torch), {target.stat().st_size / 1e6:.0f} MB, total {timer.total_s:.1f} s\n{summary(fit)}"
            )
        except BeartypeException:
            raise
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
            failed.append(identity.recording_id)
            print(f"FAILED {identity.recording_id}: {error}")
        layer_bytes: dict[str, int] = {SOMA_LAYER: target.stat().st_size} if error is None else {}
        append_record(paths.output_root() / "timing/soma_x.jsonl", segment_record(dataset.config.name, identity, timer, timer.total_s, layer_bytes, error))
    if failed:
        raise SystemExit(f"{len(failed)} of {len(pairs)} sequence(s) failed: {', '.join(failed)}")
