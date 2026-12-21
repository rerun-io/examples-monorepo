"""Replay a catalog or local segment through the slam-rs core into a viewer or a file, and report the ground-truth error.

The run and its layer are the catalog layer's (:func:`slam_rs.catalog_layer.track_layer`): one driver, one writer of
every entity. What this tool adds is where the layer goes (``RerunTyroConfig``: a viewer, a file, both), the knobs of an
experiment and the ATE against the ground truth. The trajectories are in the layer (``/world/runs/slam_rs``,
``/world/runs/slam_rs_vio``); nothing is written beside it, so a headless run keeps its trajectories only with
``--rr-config.save``.
"""

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import rerun as rr
from simplecv.catalog_video_reader import DecodeRequest, select_decode_device
from simplecv.rerun_log_utils import RerunTyroConfig

from slam_rs import BackendRequest, _core
from slam_rs.catalog_feed import (
    DEFAULT_WINDOW_S,
    CatalogSegment,
    LocalSegment,
    SegmentFeed,
    SegmentSource,
    open_segment,
)
from slam_rs.catalog_layer import LayerDetail, LayerRun, feed_options, track_layer
from slam_rs.config import SlamConfig, load_slam_config, overlay_config_text, segment_dataset
from slam_rs.reference import SMOKE_SEGMENTS, Benchmarks, ReferenceSegment, load_benchmarks, resolved_flow_config
from slam_rs.tracking import SegmentRun
from slam_rs.trajectory import Trajectory, ate, coverage
from slam_rs.vio_log import BootstrapLog, VioStage, vio_blueprint

SMOKE_SEGMENT: str = SMOKE_SEGMENTS[1]
"""Default segment: the 7.6 s rotation-dominated panorama from the smoke tier."""


def sibling_layers(base_rrd: Path) -> tuple[Path, ...]:
    """Dataforge's ``sensor_metadata`` layer of a ``<dataset>/base/<segment>.rrd``, when it is on disk beside it."""
    if base_rrd.parent.name != "base":
        return ()
    metadata: Path = base_rrd.parent.parent / "sensor_metadata" / base_rrd.name
    return (metadata,) if metadata.is_file() else ()


@dataclass(slots=True)
class Config:
    """Replay a reference segment through the slam-rs core."""

    rr_config: RerunTyroConfig = field(default_factory=RerunTyroConfig)
    """Viewer, save and headless behaviour."""
    segment: str | None = None
    """Segment id (any catalog segment; ``benchmarks.toml`` ones are scored). None replays the smoke panorama. With
    ``--rrd`` it is required: its dataset prefix picks the VIO config and IMU model the recording runs with."""
    rrd: Path | None = None
    """Local base recording; retains the selected dataset configuration and IMU model."""
    gt_rrd: Path | None = None
    """Optional local ground-truth recording; requires --rrd."""
    layer_rrd: tuple[Path, ...] = ()
    """More local layers of the --rrd segment, stacked on it. Empty takes dataforge's ``sensor_metadata`` layer beside a
    ``base/<segment>.rrd`` (``<tier>/<dataset>/sensor_metadata/<segment>.rrd``) when it exists; requires --rrd."""
    mask_entity: str | None = None
    """Segmentation masks: the name of each camera's mask entity under its ``pinhole`` (e.g. ``people_mask``
    reads ``<camera>/pinhole/people_mask``). The frontend neither detects nor keeps tracks where a camera's latest mask
    at or before its frame is nonzero (``slam_rs.frame_masks``). None tracks every pixel."""
    mask_rrd: Path | None = None
    """Local mask layer recording for ``--mask-entity``; requires --rrd. None reads the masks from the base recording or the
    catalog segment."""
    catalog: str | None = None
    """Catalog URL override; defaults to slam.toml. Exclusive with local recording files."""
    dataset: str | None = None
    """Catalog dataset that holds the segment, for a catalog that names it differently from slam.toml (e.g.
    ``dataforge.small.euroc``); None takes ``dataforge.full.<segment prefix>``. The VIO config still follows the prefix."""
    max_framesets: int | None = None
    """Stop after this many framesets; None replays the whole segment."""
    frame_stride: int = 1
    """Replay every n-th frameset. Every frame is still decoded: decimated AV1 decode is unreliable."""
    window_s: float = DEFAULT_WINDOW_S
    """Longest time window fetched from the catalog in one round trip."""
    profile: Literal["reference", "fast"] = "fast"
    """Config overlay applied before tracking."""
    backend: BackendRequest = "auto"
    """Where the frontend's pyramid, patch build and KLT tracker run.

    ``auto`` runs them on the GPU through CubeCL when this host can, otherwise
    on the CPU with one warning that names the reason. ``gpu`` stops with that
    reason instead of falling back; ``cpu`` forces the CPU port.
    """
    decode_device: DecodeRequest = "auto"
    """Video decoder: NVDEC when CUDA is available (the slam-rs-cuda environment), otherwise the CPU decoder."""
    vio_bootstrap: Literal["stereo", "inertial"] | None = None
    """Override ``config.vio_bootstrap``: how the estimator gets its first state. None keeps the dataset config's."""
    config_overlay: str | None = None
    """A JSON object merged into the VIO config's ``value0`` before it is parsed (a nested object updates the section it
    names), e.g. ``{"backend.loop_closing": {"frame_time_margin_s": 120.0}}``; None changes nothing. The layer's config
    hash covers the merged text."""
    blank_cameras: tuple[int, ...] = ()
    """Cameras fed black images instead of their frames: a mono-inertial proxy on a stereo recording (:attr:`SegmentFeed.blank_cameras`)."""
    cameras: tuple[str, ...] | None = None
    """Cameras to feed, by ``name`` static or ``cam_NN`` id, in this order (e.g. ``cam_00`` for one camera of a rig, mono
    with its IMU); None feeds slam.toml's choice for the dataset, else every video camera."""
    decode_threads: int = 1
    """PyAV decoder threads per camera stream (CPU decode); the Insta360 lenses decode at about 2.6x real time with 4."""
    map: Literal["off", "offline", "realtime"] | None = None
    """The back end's persistent keyframe map, drawn under ``/world/runs/slam_rs``; None keeps the profile's.

    On by default (``backend.enabled``). ``offline`` steps it inline (tracking waits, results
    repeat); ``realtime`` runs it on its own thread (tracking never waits); ``off`` builds none. The VIO poses are the
    same in all three.
    """
    gba: bool = True
    """With the map on: run the global BA on the map after loops and PGO (``Vio.finish_map``) and re-anchor the final
    trajectory on its keyframes, drawn under ``/world/runs/slam_rs/gba``. ``--no-gba`` re-anchors on the map as loops and PGO left it. The raw VIO is unchanged."""
    animate_base_rig: bool = False
    """On a segment without ground truth: also move the dataset's rig ``/world/rig_00`` with the final run, as the catalog
    layer does there, so views rooted at the rig follow it when this recording is viewed beside the base alone."""
    detail: LayerDetail = "full"
    """What the layer holds (:data:`slam_rs.catalog_layer.LayerDetail`): ``poses`` measures the estimator with the layer's
    paths alone."""


def main(config: Config) -> None:
    """Replay one segment, log its layer and report the error.

    Args:
        config: Parsed CLI options.
    """
    if config.segment is None and config.rrd is not None:
        raise ValueError("--rrd needs --segment: its dataset prefix picks the VIO config and IMU model for the recording")
    segment_id: str = config.segment or SMOKE_SEGMENT
    settings: SlamConfig = load_slam_config()
    benchmarks: Benchmarks = load_benchmarks(settings)
    listed: ReferenceSegment | None = next((s for s in benchmarks.segments if s.segment_id == segment_id), None)
    dataset_name: str = listed.dataset_name if listed is not None else segment_dataset(segment_id)
    vio_config: _core.VioConfig
    config_text: str
    if listed is not None:
        vio_config, config_text = resolved_flow_config(settings, listed, profile=config.profile)
    else:
        # RoboCap and ARKitScenes have their own slam.toml sections; any other unknown dataset is refused.
        config_text = settings.dataset_config_text(dataset_name, profile=config.profile)
        vio_config = _core.VioConfig.from_json(config_text)
    if config.config_overlay is not None:
        config_text = overlay_config_text(config_text, config.config_overlay)
        vio_config = _core.VioConfig.from_json(config_text)
    if config.vio_bootstrap is not None:
        vio_config.vio_bootstrap = config.vio_bootstrap
    if config.map is not None:
        vio_config = vio_config.with_backend(config.map)
    if config.mask_rrd is not None and config.mask_entity is None:
        raise ValueError("--mask-rrd names a layer; --mask-entity names the masks in it")
    source: SegmentSource
    origin: str
    if config.rrd is not None:
        if config.catalog is not None:
            raise ValueError("--catalog and --rrd name two sources for one replay")
        if config.dataset is not None:
            raise ValueError("--dataset names a catalog dataset; --rrd reads a local recording")
        layers: tuple[Path, ...] = config.layer_rrd
        if not layers and (layers := sibling_layers(config.rrd)):
            print(f"stacking {layers[0]} on {config.rrd} (dataforge's sensor_metadata layer beside it; --layer-rrd names layers explicitly)")
        source = LocalSegment(config.rrd, config.gt_rrd, config.mask_rrd, layers)
        origin = " + ".join(str(path) for path in (config.rrd, *layers))
    else:
        if config.gt_rrd is not None or config.mask_rrd is not None or config.layer_rrd:
            raise ValueError("--gt-rrd, --mask-rrd and --layer-rrd require --rrd")
        origin = config.catalog or settings.catalog_url
        source = CatalogSegment(origin, config.dataset or dataset_name, segment_id)
    print(
        f"replaying {segment_id} ({f'{listed.tier} tier' if listed is not None else 'not in the reference set: ground truth only'}) from {origin}"
    )

    feed: SegmentFeed
    with open_segment(
        source,
        options=feed_options(settings, dataset_name, config.cameras, config.decode_threads),
        frame_stride=config.frame_stride,
        window_s=config.window_s,
        decode_device=select_decode_device(config.decode_device),
        mask_entity=config.mask_entity,
    ) as feed:
        print(
            f"{len(feed.cameras)} cameras, {len(feed.frame_t_ns)} framesets, ground truth "
            f"{'attached' if feed.has_ground_truth else 'absent'}, clock offset {feed.capture_start_time_ns} ns"
        )
        if not feed.has_ground_truth:
            print("ground truth absent, not scored")
        elif config.animate_base_rig:
            raise ValueError("--animate-base-rig: this segment has ground truth, and the gt layer owns /world/rig_00")
        unknown: list[int] = [camera for camera in config.blank_cameras if not 0 <= camera < len(feed.cameras)]
        if unknown:
            raise ValueError(f"--blank-cameras {unknown}: the rig has cameras 0..{len(feed.cameras) - 1}")
        if config.blank_cameras:
            feed = dataclasses.replace(feed, blank_cameras=config.blank_cameras)
        calibration: _core.Calibration = _core.Calibration.from_catalog(feed.cameras, feed.imu)
        # Everything this constructor refuses is the caller's own request —
        # a configuration this port does not run, or ``--backend gpu`` on a
        # host with no driver, no device or no adapter — and the shim
        # (:func:`slam_rs.apis.run`) is what turns it into one sentence and a
        # non-zero exit rather than a traceback through the feed.
        vio: _core.Vio = _core.Vio(calibration, vio_config, backend=config.backend)
        print(f"frontend backend: {vio.backend}" + (f" ({_core.gpu_backend})" if vio.gpu else ""))
        rr.send_blueprint(vio_blueprint(feed.camera_positions))
        recording: rr.RecordingStream | None = rr.get_global_data_recording()
        assert recording is not None, "RerunTyroConfig sets up the global recording"
        layer: LayerRun = track_layer(
            recording, feed, vio, config_text=config_text, calibration=calibration, run_gba=config.gba, detail=config.detail,
            profile=config.profile, animate_base_rig=config.animate_base_rig, strict=False,
            max_framesets=config.max_framesets,
        )
        first_t_ns: int = int(feed.frame_t_ns[0])

    run: SegmentRun = layer.run
    stage: VioStage | None = layer.stage
    print(f"{run.framesets} framesets in {run.wall_s:.1f} s ({run.framesets / max(run.wall_s, 1e-9):.1f} fps)")
    if stage is not None:
        print(stage.times.line("frameset"))
        print(stage.summary())
        if (line := BootstrapLog.summary(stage.lockstep.vio, first_t_ns)) is not None:
            print(line)
        if (shutter := stage.lockstep.vio.rolling_shutter_frames) is not None:
            print(f"rolling shutter: {shutter[0]} frames corrected, {shutter[1]} left raw (no gyro coverage at the frame time)")
        if stage.keypoints:
            print(
                f"keypoints held per frameset (all cameras): median {np.median(stage.keypoints):.0f}, "
                f"mean {np.mean(stage.keypoints):.1f}, min {np.min(stage.keypoints)}, max {np.max(stage.keypoints)}"
            )
    print(f"Vio.track median {run.median_tracker_ms:.2f} ms")
    if run.uncovered():
        raise SystemExit(f"{run.uncovered()} framesets never got the inertial samples that cover them")

    estimate: Trajectory = run.estimate
    # The final run: the GBA on the map after loops and PGO, then the raw VIO re-anchored on its keyframes (the raw
    # VIO itself with the back end off). A failed GBA falls back to the map after loops and PGO.
    final: Trajectory = estimate if run.final is None else run.final
    if run.gba_failure is not None:
        print(f"global BA: failed: {run.gba_failure}")
    print(f"{len(estimate)} tracked poses")
    if run.map_result is not None and run.map_result.gba is not None:
        print(f"global BA: {run.map_result.gba!r}")
    if len(estimate) == 0:
        print("no ATE: the estimator reported no tracked pose")
        return
    reference: Trajectory = run.ground_truth
    if len(reference) == 0:
        return
    print(f"vs ground truth, {coverage(reference, estimate):.1%} of its span covered")
    print(f"raw VIO: {ate(estimate, reference).summary()}")
    print(f"final: {ate(final, reference).summary()}")
