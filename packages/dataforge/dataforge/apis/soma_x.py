"""``dataforge-soma-x``: write the SOMA-X ``hand_mesh`` layer of converted segments from their ``pose`` layers (GPU step).

Runs in the ``dataforge-soma-x`` environment (CUDA torch, SOMA-X and somafit); dataforge's own environments stay CPU-only.
For each segment it reads the source's MANO parameters in the world from the pose layer (the dataset's reader in
``SOURCES``), poses MANO and fits SOMA-X to it (``dataforge.soma_x_fit``: somafit on the GPU, or on the CPU with
``--device cpu``), and writes ``<output_root>/hand_mesh/<recording_id>.rrd`` (``dataforge.soma_x``) with the fit errors as
layer properties. Stage times go to ``<output_root>/timing/soma_x.jsonl``.
"""

import sys
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import rerun as rr
from jaxtyping import Bool, Float32
from numpy import ndarray
from simplecv.run_record import start_run
from somafit import Device, Fitted, Side

from dataforge import paths, soma_x
from dataforge.datasets.base import RUN_ENVIRONMENT, DataforgeDataset, DataforgeDatasetConfig, select_recordings
from dataforge.datasets.gsi_robocap import GsiRobocapConfig
from dataforge.datasets.gsi_robocap_hands import read_hands as gsi_robocap_hands
from dataforge.identity import SequenceIdentity
from dataforge.soma_x_fit import HandFitter, mano_model
from dataforge.timing import ConvertRecord, SequenceTimer, append_record

# Beartype runs only under pytest (pytest-beartype imports it); its violations must escape broad handlers then.
BeartypeException: tuple[type[Exception], ...] = (sys.modules["beartype.roar"].BeartypeException,) if "beartype.roar" in sys.modules else ()


@dataclass(frozen=True, slots=True)
class ManoSource:
    """A dataset the step fits: its default config, and its reader of both hands' MANO parameters in the world from a pose
    layer (somafit's convention)."""

    config: Callable[[], DataforgeDatasetConfig]
    read: Callable[[Path], list[soma_x.SourceHand]]


SOURCES: dict[str, ManoSource] = {"gsi-robocap": ManoSource(GsiRobocapConfig, gsi_robocap_hands)}
"""The datasets the step fits, by catalog name. Named here rather than looked up in ``datasets.registry``, which imports
every dataset (0.8 s of the step's start-up)."""

READERS: int = 4
"""Reader threads: a read decodes Arrow columns and mostly runs without the GIL, so reads run side by side. Since somafit
poses MANO, a GSI read takes ~25 ms and one reader keeps up with the fit on a local disk (100 episodes: 1 reader 7.1-7.5 s,
4 readers 6.6-7.6 s); the four hide storage latency, as on the NAS."""
READ_AHEAD: int = 8
"""Segments queued for reading ahead of the fit: twice the readers, so they keep reading while the first fit builds its
fitters."""


@dataclass
class Config:
    """Fit SOMA-X hands to converted segments and write their ``hand_mesh`` layer."""

    dataset: str
    """Catalog dataset name; one of ``SOURCES``."""
    output_root: Path = field(default_factory=paths.output_root)
    """The converted tree: reads ``pose/``, writes ``hand_mesh/`` and ``timing/soma_x.jsonl``."""
    sequences: tuple[str, ...] | None = None
    """Segments to fit, named as every verb names them (``datasets.base.select_recordings``: a key, a recording id or a part);
    None fits every converted one. A name that matches no pose layer is an error."""
    force: bool = False
    """Rewrite a ``hand_mesh`` layer that already exists."""
    device: Device = "gpu"
    """Where somafit fits: ``gpu`` (somafit's GPU runtime: NVIDIA, or the Apple GPU of a Mac build) or ``cpu`` (every core,
    about half the 5090's speed)."""


def percentiles(values: Float32[ndarray, "n"]) -> dict[str, float]:
    """Median, p95 and max of the finite values; NaN without any."""
    finite: Float32[ndarray, "k"] = values[np.isfinite(values)]
    if not len(finite):
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {"median": float(np.median(finite)), "p95": float(np.percentile(finite, 95)), "max": float(finite.max())}


def fit_hand(fitter: HandFitter, hand: soma_x.SourceHand) -> soma_x.HandFit:
    """One hand's fit over every row: rows without a source hand stay NaN; rows over the trust bar keep their errors, not their mesh."""
    count: int = len(hand.times_ns)
    rows: int = int(hand.present.sum())
    joints: int = len(fitter.skeleton.parents)
    rotations: Float32[ndarray, "t j 3"] = np.full((count, joints, 3), np.nan, dtype=np.float32)
    translation: Float32[ndarray, "t 3"] = np.full((count, 3), np.nan, dtype=np.float32)
    fit_error: Float32[ndarray, "t"] = np.full(count, np.nan, dtype=np.float32)
    joint_error: Float32[ndarray, "t"] = np.full(count, np.nan, dtype=np.float32)
    vertices: Float32[ndarray, "k v 3"] = np.zeros((0, 134, 3), dtype=np.float32)
    fitted_joints: Float32[ndarray, "k j 3"] = np.zeros((0, joints, 3), dtype=np.float32)
    if rows:
        fitted: Fitted = fitter.fit(hand.betas, hand.rotations, hand.wrist)
        rotations[hand.present], translation[hand.present] = fitted.rotations, fitted.root_translation
        fit_error[hand.present], joint_error[hand.present] = fitted.fit_error_mm, fitter.joint_error_mm(fitted, hand.keypoints)
        keep: Bool[ndarray, "k"] = fitted.fit_error_mm <= soma_x.MAX_MEDIAN_ERROR_MM
        vertices, fitted_joints = fitted.vertices[keep], fitted.joints[keep]
    return soma_x.HandFit(
        times_ns=hand.times_ns,
        frame_indices=hand.frame_indices,
        trusted=np.isfinite(fit_error) & (fit_error <= soma_x.MAX_MEDIAN_ERROR_MM),
        vertices=vertices,
        joints=fitted_joints,
        rotations=rotations,
        root_translation=translation,
        identity=hand.betas,
        fit_error_mm=fit_error,
        joint_error_mm=joint_error,
    )


def layer_properties(fits: dict[str, soma_x.HandFit], skeletons: dict[str, soma_x.HandSkeleton]) -> rr.AnyValues:
    """``property:hand_mesh:*``: the model and its level, then per side the fit and joint error percentiles, trusted and flagged rows."""
    skeleton: soma_x.HandSkeleton = next(iter(skeletons.values()))
    fields: dict[str, float | int | str] = {
        "model": "SOMA-X",
        "lod": soma_x.LOD,
        "fit_lod": soma_x.FIT_LOD,
        "num_vertices": int(skeleton.faces.max()) + 1,
        "num_faces": len(skeleton.faces),
        "assets_repo": soma_x.SOMA_X_REPO_ID,
        "assets_revision": soma_x.SOMA_X_REVISION,
        "method": "SOMA-X PoseInversion on the source MANO mesh carried to SOMA's topology (upstream tools/hand/mano2soma), fitted by somafit",
        "max_median_error_mm": soma_x.MAX_MEDIAN_ERROR_MM,
        "joint_flag_mm": soma_x.JOINT_FLAG_MM,
    }
    for side, fit in fits.items():
        fitted: Bool[ndarray, "t"] = np.isfinite(fit.fit_error_mm)
        for name, values in (("fit_error_mm", fit.fit_error_mm), ("joint_error_mm", fit.joint_error_mm)):
            fields.update({f"{side}_{name}_{stat}": value for stat, value in percentiles(values).items()})
        fields[f"{side}_fitted_rows"] = int(fitted.sum())
        fields[f"{side}_trusted_rows"] = int(fit.trusted.sum())
        fields[f"{side}_flagged_rows"] = int((fit.joint_error_mm[fitted] > soma_x.JOINT_FLAG_MM).sum())
    return rr.AnyValues(**fields)  # pyrefly: ignore[bad-argument-type]  # an unpacked str dict could, to pyrefly, fill drop_untyped_nones


def read_segment(dataset: DataforgeDataset, pose: Path, timer: SequenceTimer) -> list[soma_x.SourceHand]:
    """The source's MANO hands of one segment, as parameters in the world; timed as ``read``."""
    with timer.stage("read"):
        return SOURCES[dataset.config.name].read(pose)


FitterKey = tuple[Side, bool]
"""A fitter's side, and whether it mirrors the left model's shape directions (``fit_segment``'s cache key)."""


def fitter_key(side: Side, fix_left_shapedirs: bool) -> FitterKey:
    """The fitter a hand needs: only the left side uses ``fix_left_shapedirs``."""
    return side, fix_left_shapedirs and side == "left"


def build_fitter(key: FitterKey, device: Device) -> HandFitter:
    """One side's fitter, built on ``device``."""
    side, fix = key
    return HandFitter(side, mano_model=mano_model(side), fix_left_shapedirs=fix, device=device)


def fit_segment(
    fitters: dict[FitterKey, HandFitter], hands: list[soma_x.SourceHand], timer: SequenceTimer, *, device: Device
) -> tuple[dict[str, soma_x.HandFit], dict[str, soma_x.HandSkeleton]]:
    """Fit both hands of one segment, building a side's fitter on first use; timed as ``setup`` and ``fit:<side>``.

    The fitters build one after the other: building two at once runs py-soma-x's table export in two threads, and Warp
    raises "entering a tape while one is already active" (it saved ~0.3 s)."""
    fits: dict[str, soma_x.HandFit] = {}
    skeletons: dict[str, soma_x.HandSkeleton] = {}
    for hand in hands:
        key: FitterKey = fitter_key(hand.side, hand.fix_left_shapedirs)
        if key not in fitters:
            with timer.stage("setup"):
                fitters[key] = build_fitter(key, device)
        with timer.stage(f"fit:{hand.side}"):
            fits[hand.side] = fit_hand(fitters[key], hand)
        skeletons[hand.side] = fitters[key].skeleton
    return fits, skeletons


def write_segment(
    dataset: DataforgeDataset,
    identity: SequenceIdentity,
    target: Path,
    hands: list[soma_x.SourceHand],
    fitted: tuple[dict[str, soma_x.HandFit], dict[str, soma_x.HandSkeleton]],
    timer: SequenceTimer,
) -> None:
    """Write one segment's ``hand_mesh`` layer and print its fit summary; timed as ``write:hand_mesh``. The layer's run record
    starts with the segment (``timer``), as its timing record does, not with the dataset."""
    fits, skeletons = fitted
    with (
        timer.stage(f"write:{paths.HAND_MESH_LAYER}"),
        dataset.layer_recording(identity, paths.HAND_MESH_LAYER, target, started_at=timer.started_at) as recording,
    ):
        for hand in hands:
            soma_x.log_hand_fit(recording, hand.side, fit=fits[hand.side], skeleton=skeletons[hand.side], source=hand.source)
        recording.send_property(paths.HAND_MESH_LAYER, layer_properties(fits, skeletons))
    for side, fit in fits.items():
        error, joint = percentiles(fit.fit_error_mm), percentiles(fit.joint_error_mm)
        print(
            f"  {identity.recording_id} {side}: fit {error['median']:.2f}/{error['p95']:.2f}/{error['max']:.2f} mm, "
            f"joints {joint['median']:.2f}/{joint['p95']:.2f}/{joint['max']:.2f} mm (median/p95/max), {int(fit.trusted.sum())}/{len(fit.trusted)} trusted"
        )


def failure_text(future: Future) -> str | None:
    """A future's failure as ``Type: message``, once it is done. A beartype violation, or a ``BaseException`` that is not an
    ``Exception`` (``KeyboardInterrupt``, ``SystemExit``), is raised, not recorded."""
    failure: BaseException | None = future.exception()
    if failure is None:
        return None
    if not isinstance(failure, Exception) or (BeartypeException and isinstance(failure, BeartypeException)):
        raise failure
    return f"{type(failure).__name__}: {failure}"


def main(config: Config) -> None:
    """Fit every selected converted segment that has no ``hand_mesh`` layer yet (all of them with ``force``).

    The fit (MANO posed and SOMA-X fitted by somafit) runs on this thread while ``READERS`` threads read the next
    ``READ_AHEAD`` segments and another writes the previous one.
    """
    if config.dataset not in SOURCES:
        raise ValueError(f"dataforge-soma-x has no MANO reader for {config.dataset!r}; known: {sorted(SOURCES)}")
    dataset: DataforgeDataset = SOURCES[config.dataset].config().setup()
    # One run identity for every layer the step writes, as convert's: taking it per layer (git, nvidia-smi, a hash of the
    # dirty files) cost 5 s of the writer's 6.6 s per 100 segments.
    dataset.run = start_run(config, source=Path(__file__), environment=RUN_ENVIRONMENT)
    poses: list[Path] = select_recordings(paths.layer_files(config.output_root / "pose", config.dataset), config.dataset, config.sequences)
    identities: list[tuple[SequenceIdentity, Path]] = [(SequenceIdentity(config.dataset, tuple(pose.stem.split("__")[1:])), pose) for pose in poses]
    todo: list[tuple[SequenceIdentity, Path, Path]] = [
        (identity, pose, target)
        for identity, pose in identities
        # paths.write_target: an existing hand_mesh is skipped, or under --force rebuilt as a new version beside it.
        if not (target := paths.write_target(paths.rrd_path(config.output_root, layer=paths.HAND_MESH_LAYER, identity=identity), force=config.force)).is_file()
    ]
    print(f"dataforge-soma-x: {len(todo)} of {len(identities)} segment(s) of {config.dataset} under {config.output_root}")
    fitters: dict[FitterKey, HandFitter] = {}
    timers: dict[int, SequenceTimer] = {}  # each starts when its read is queued, READ_AHEAD segments ahead
    failed: list[str] = []

    def finish(index: int, error: str | None, total_s: float) -> None:
        """Append the segment's timing record; ``total_s`` is frozen when its last stage ended, not when this runs."""
        identity, _, target = todo[index]
        layer_bytes: dict[str, int] = {paths.HAND_MESH_LAYER: target.stat().st_size} if error is None else {}
        record: ConvertRecord = soma_x.segment_record(dataset.config.name, identity, timers.pop(index), total_s, layer_bytes, error)
        append_record(config.output_root / "timing/soma_x.jsonl", record)
        if error is not None:
            print(f"FAILED {identity.recording_id}: {error}")
            failed.append(identity.recording_id)

    with ThreadPoolExecutor(READERS, thread_name_prefix="soma-x-read") as reader, ThreadPoolExecutor(1, thread_name_prefix="soma-x-write") as writer:

        def queue_read(index: int) -> Future[list[soma_x.SourceHand]]:
            timers[index] = SequenceTimer()
            return reader.submit(read_segment, dataset, todo[index][1], timers[index])

        def write_timed(index: int, hands: list[soma_x.SourceHand], fitted: tuple[dict[str, soma_x.HandFit], dict[str, soma_x.HandSkeleton]]) -> float:
            identity, _, target = todo[index]
            write_segment(dataset, identity, target, hands, fitted, timers[index])
            return timers[index].total_s

        def finish_write(index: int, future: Future[float]) -> None:
            error: str | None = failure_text(future)  # waits for the write
            finish(index, error, future.result() if error is None else timers[index].total_s)

        reads: dict[int, Future[list[soma_x.SourceHand]]] = {index: queue_read(index) for index in range(min(READ_AHEAD, len(todo)))}
        writing: tuple[int, Future[float]] | None = None  # one write in flight: it overlaps the next fit, and memory stays bounded
        for index in range(len(todo)):
            if index + READ_AHEAD < len(todo):  # keep READ_AHEAD segments reading
                reads[index + READ_AHEAD] = queue_read(index + READ_AHEAD)
            read: Future[list[soma_x.SourceHand]] = reads.pop(index)
            error: str | None = failure_text(read)  # waits for the read
            if error is None:
                try:
                    fitted = fit_segment(fitters, read.result(), timers[index], device=config.device)
                except BeartypeException:
                    raise
                except Exception as failure:
                    error = f"{type(failure).__name__}: {failure}"
                else:
                    if writing is not None:
                        finish_write(*writing)  # the previous write ran during this fit
                    writing = (index, writer.submit(write_timed, index, read.result(), fitted))
            if error is not None:
                finish(index, error, timers[index].total_s)
        if writing is not None:
            finish_write(*writing)
    if failed:
        raise SystemExit(f"{len(failed)} of {len(identities)} segment(s) failed: {', '.join(failed)}")
