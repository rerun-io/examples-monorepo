"""The SOMA-X side of ``dataforge-ingest`` (``dataforge.apis.ingest``): what its fit processes run.

A fit process forks from the ingest's forkserver (which never touches the GPU), imports somafit and builds one fitter per side
once (``start``), then reads, fits and writes one segment per task with dataforge-soma-x's own functions (``apis.soma_x``).
The GPU is initialised here only, never in the forkserver or in the command's process.
"""

from pathlib import Path
from typing import Literal

from simplecv.run_record import RunStart

from dataforge import paths, soma_x
from dataforge.apis.soma_x import FitterKey, build_fitter, fit_segment, fitter_key, read_segment, write_segment
from dataforge.datasets.base import DataforgeDataset
from dataforge.datasets.gsi_robocap import GsiRobocapConfig
from dataforge.datasets.gsi_robocap_hands import FIX_LEFT_SHAPEDIRS
from dataforge.identity import SequenceIdentity
from dataforge.soma_x_fit import HandFitter
from dataforge.timing import ConvertRecord, SequenceTimer

WARM_FITTERS: tuple[FitterKey, ...] = (fitter_key("left", FIX_LEFT_SHAPEDIRS), fitter_key("right", FIX_LEFT_SHAPEDIRS))
"""The fitters GSI's hands need, by ``fit_segment``'s keys."""

WORKER_DATASET: list[DataforgeDataset] = []
"""This process's dataset, set up once by ``start``."""
WORKER_FITTERS: dict[FitterKey, HandFitter] = {}
"""This process's fitters, built once by ``start``."""
WORKER_DEVICE: list[Literal["gpu", "cpu"]] = []
"""Where this process fits."""


def start(device: Literal["gpu", "cpu"], run_start: RunStart) -> None:
    """Set up one fit process: the dataset its layers are written by, with the command's run identity, and both fitters."""
    dataset: DataforgeDataset = GsiRobocapConfig().setup()
    dataset.run = run_start
    WORKER_DATASET.append(dataset)
    WORKER_DEVICE.append(device)
    for key in WARM_FITTERS:
        WORKER_FITTERS[key] = build_fitter(key, device)


def ready() -> None:
    """Do nothing: one such task per process starts it, and builds its fitters, before the first pose layer lands."""


def fit(identity: SequenceIdentity, pose: Path, target: Path) -> ConvertRecord:
    """Read one segment's pose layer, fit both hands and write its hand_mesh layer to ``target``; its ``timing/soma_x.jsonl`` record."""
    timer: SequenceTimer = SequenceTimer()
    hands: list[soma_x.SourceHand] = read_segment(WORKER_DATASET[0], pose, timer)
    fitted: tuple[dict[str, soma_x.HandFit], dict[str, soma_x.HandSkeleton]] = fit_segment(WORKER_FITTERS, hands, timer, device=WORKER_DEVICE[0])
    write_segment(WORKER_DATASET[0], identity, target, hands, fitted, timer)
    return soma_x.segment_record(GsiRobocapConfig.command, identity, timer, timer.total_s, {paths.HAND_MESH_LAYER: target.stat().st_size}, None)
