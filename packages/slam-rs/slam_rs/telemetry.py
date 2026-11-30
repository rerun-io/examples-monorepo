"""Own SLAM telemetry packets and the handoff between the tracker and Rerun writer."""

import time
from dataclasses import dataclass, field

import numpy as np
import rerun as rr
from jaxtyping import UInt8
from numpy import ndarray
from simplecv.stage_times import StageTimes

from slam_rs import _core
from slam_rs.catalog_feed import ColorCopy, Frameset, SegmentFeed
from slam_rs.columns import ColumnLog
from slam_rs.gba_log import log_map_result
from slam_rs.stage_diagnostics import StageDiagnostics
from slam_rs.stage_schema import EVENTS, MAP, STATS
from slam_rs.stage_worker import StageWorker
from slam_rs.tracking import DropReason, Lockstep
from slam_rs.trajectory import Trajectory
from slam_rs.vio_log import VioLogger

BOOTSTRAP_ENTITY: str = f"{MAP}/bootstrap"
"""Where the inertial bootstrap's attempts go, one row per attempt at the frameset that ran it."""


@dataclass(slots=True)
class BootstrapLog:
    """The inertial bootstrap in the result recording: each attempt when it happens, the status as a recording property.

    The attempts are logged as the run makes them, so a bootstrap that never accepts and stops the run is still in
    the recording. Nothing is logged on the stereo start.
    """

    cam_time_offset_ns: int
    """The feed's :attr:`ImuCalib.cam_time_offset_ns`: the attempts' stamps are on the estimator's clock."""
    columns: ColumnLog
    """Where the attempts' rows are held (the run's :attr:`VioLogger.columns`), and the recording the status goes to."""
    logged: int = 0
    """Attempts already in the recording."""
    accepted: bool = False
    """Whether the recording already holds the accepted status."""

    def log_new(self, vio: _core.Vio) -> None:
        """Log the attempts made since the last call, at their own frameset time, and the status when it changed.

        Args:
            vio: The pipeline that runs the bootstrap.
        """
        report: _core.BootstrapReport | None = vio.bootstrap_report()
        if report is None:
            return
        attempts: list[_core.BootstrapAttempt] = report.attempts
        for attempt in attempts[self.logged :]:
            t: int = attempt.last_t_ns - self.cam_time_offset_ns
            self.columns.add(BOOTSTRAP_ENTITY, rr.AnyValues.columns, t, verdict=attempt.verdict, accepted=attempt.accepted, first_t_ns=attempt.first_t_ns,
                             frames=attempt.frames, tracks=attempt.tracks, tracks_used=attempt.tracks_used)
            quality: dict[str, float | None] = {
                "window_s": (attempt.last_t_ns - attempt.first_t_ns) * 1e-9,
                "excitation_mps2": attempt.excitation_mps2,
                "residual_rms_rad": attempt.residual_rms_rad,
                "condition": attempt.condition,
                "gravity_norm_unconstrained": attempt.gravity_norm_unconstrained,
                "scale_sigma": attempt.scale_sigma,
            }
            for name, value in quality.items():
                if value is not None:
                    self.columns.add(f"{BOOTSTRAP_ENTITY}/{name}", rr.Scalars.columns, t, scalars=value)
        accepted: bool = report.start_t_ns is not None
        if len(attempts) == self.logged and accepted == self.accepted:
            return
        self.logged = len(attempts)
        self.accepted = accepted
        # A recording property holds the latest value: on a run that stops this is the status where it stopped.
        rr.send_property(
            "bootstrap",
            rr.AnyValues(
                status="accepted" if accepted else "bootstrapping",
                attempts=len(attempts),
                start_t_ns=report.start_t_ns,
                accepted_at_t_ns=report.accepted_at_t_ns,
                replayed=report.replayed,
            ),
            recording=self.columns.recording,
        )

    @staticmethod
    def summary(vio: _core.Vio, first_t_ns: int) -> str | None:
        """One line on the bootstrap for the console, or None on the stereo start.

        Args:
            vio: The pipeline that ran.
            first_t_ns: The segment's first frameset time, the origin of the printed seconds.
        """
        report: _core.BootstrapReport | None = vio.bootstrap_report()
        if report is None:
            return None
        verdicts: list[str] = [attempt.verdict for attempt in report.attempts]
        if report.start_t_ns is None or report.accepted_at_t_ns is None:
            return f"inertial bootstrap: {len(verdicts)} attempts {verdicts}; no window accepted"
        return (
            f"inertial bootstrap: {len(verdicts)} attempts {verdicts}; started at {(report.start_t_ns - first_t_ns) * 1e-9:.2f} s, "
            f"first pose at {(report.accepted_at_t_ns - first_t_ns) * 1e-9:.2f} s, {report.replayed} framesets replayed"
        )


@dataclass(frozen=True, slots=True)
class TrackedTelemetry:
    """Owned frontend and estimator results captured before tracking the next input."""

    result: _core.VioResult
    snapshot: _core.VioSnapshot
    frame: _core.FlowFrame
    elapsed_ms: float
    map_delta: _core.MapDelta | None
    colors: list[UInt8[ndarray, "ch cw 3"]] | None
    color_copies: tuple[ColorCopy, ...]


@dataclass(frozen=True, slots=True)
class InputTelemetry:
    t_ns: int
    samples: int
    last_sample_ns: int | None


type Packet = TrackedTelemetry | InputTelemetry | _core.ReviewBatch


@dataclass(slots=True)
class TelemetryWriter:
    """The worker's column logger and the state it updates while consuming packets."""

    logger: VioLogger
    review_feed: SegmentFeed | None
    timings: StageTimes | None
    keypoints: list[int] = field(default_factory=list)
    packets: int = 0

    def write(self, packet: Packet) -> None:
        started: float = time.monotonic()
        diagnostics: StageDiagnostics | None = self.logger.diagnostics
        if isinstance(packet, InputTelemetry):
            assert diagnostics is not None
            diagnostics.input_imu(packet.t_ns, packet.samples, packet.last_sample_ns)
        elif isinstance(packet, _core.ReviewBatch):
            assert diagnostics is not None and self.review_feed is not None
            diagnostics.review_batch(packet, self.review_feed)
        else:
            colors = packet.colors
            if diagnostics is not None and packet.color_copies:
                copy_at: float = time.monotonic()
                colors = [copy() for copy in packet.color_copies]
                diagnostics.color_copy_ms += 1e3 * (time.monotonic() - copy_at)
            if diagnostics is not None and colors is not None:
                diagnostics.color_keyframes += 1
                diagnostics.color_bytes += sum(color.nbytes for color in colors)
            self.logger.log(packet.result, packet.snapshot, packet.frame, packet.elapsed_ms, packet.map_delta, colors)
            self.keypoints.append(sum(packet.frame.num_tracks(camera) for camera in range(packet.frame.camera_count)))
        self.packets += 1
        if self.packets % 64 == 0:
            self.logger.flush()
        if self.timings is not None:
            self.timings.add("writer packets", 1e3 * (time.monotonic() - started))


class VioStage:
    """Capture the current estimator results and return the logger to the caller after the drain."""

    def __init__(
        self, lockstep: Lockstep, logger: VioLogger, *, deferred: bool = False, review_feed: SegmentFeed | None = None,
        timings: StageTimes | None = None,
    ) -> None:
        self.lockstep = lockstep
        self.times = StageTimes()
        self.timings = timings
        self.bootstrap = BootstrapLog(logger.cam_time_offset_ns, logger.columns)
        self.map_keyframes_every_ns = logger.map_keyframes_every_ns
        self.stage_diagnostics = logger.diagnostics is not None
        self.review_feed = review_feed
        self._writer = TelemetryWriter(logger, review_feed, timings)
        self.worker: StageWorker[Packet] | None = StageWorker(self._writer.write, capacity=64) if deferred else None
        self.calls_seen = 0
        self.first_overflow_ns: int | None = None
        self.map_revision = 0
        self.last_map_read_ns: int | None = None
        self.last_tracked_ns: int | None = None

    @property
    def logger(self) -> VioLogger:
        """The column logger after it leaves the worker, or during inline replay."""
        assert self.worker is None
        return self._writer.logger

    @property
    def keypoints(self) -> list[int]:
        """Per-frameset keypoint counts after logging."""
        assert self.worker is None
        return self._writer.keypoints

    def consumed(self, frameset: Frameset) -> None:
        """After a frameset's push: the new ``track`` calls' stage times and the bootstrap's attempts.

        Args:
            frameset: The frameset just pushed.
        """
        vio: _core.Vio = self.lockstep.vio
        calls: list[float] = self.lockstep.consumed_ms[self.calls_seen :]
        self.calls_seen = len(self.lockstep.consumed_ms)
        if calls:
            # The breakdown belongs to the last call; a frameset released from the IMU hold adds a second one.
            frontend: dict[str, float] = vio.frontend_timings_ms
            flow: float = frontend["pyramid"] + frontend["detect"] + frontend["track"] + frontend["stereo"]
            self.times.add("track", sum(calls))
            self.times.add("frontend", flow)
            self.times.add("imu", frontend["imu"])
            self.times.add("estimator", calls[-1] - flow - frontend["imu"])
        if self.worker is None:
            self.bootstrap.log_new(vio)
        if self.stage_diagnostics and self._accept_optional(frameset.t_ns):
            count: int = len(frameset.imu)
            packet = InputTelemetry(frameset.t_ns, count, int(frameset.imu.t_ns[-1]) if count else None)
            self._submit(packet)
        if self.review_feed is not None and self.calls_seen % 8 == 0 and self.worker is not None and self.worker.optional_room:
            batch: _core.ReviewBatch | None = vio.take_stage_reviews()
            if batch is not None and batch.has_events:
                self._submit(batch)

    def tracked(self, held: Frameset, result: _core.VioResult) -> None:
        """Log a result with the keypoints and timestamp of its own input frame."""
        self.last_tracked_ns = held.t_ns
        if self.worker is not None and self.worker.full:
            raise RuntimeError("required full-detail telemetry overflow; refusing to export an incomplete layer")
        started: float = time.monotonic()
        snapshot: _core.VioSnapshot | None = self.lockstep.vio.snapshot()
        frame: _core.FlowFrame = self.lockstep.flow_frame()
        assert snapshot is not None, f"frameset {held.t_ns} tracked without a window snapshot"
        assert frame.t_ns == result.t_ns
        if self.worker is None:
            map_delta = self.logger.read_map(self.lockstep.vio, snapshot)
        elif self.last_map_read_ns is None or snapshot.t_ns - self.last_map_read_ns >= self.map_keyframes_every_ns:
            map_delta = self.lockstep.vio.map_delta(self.map_revision)
            self.last_map_read_ns = snapshot.t_ns
            if map_delta is not None:
                self.map_revision = map_delta.revision
        else:
            map_delta = None
        keyframe_colors: bool = not self.stage_diagnostics or snapshot.took_keyframe
        self._submit(TrackedTelemetry(result, snapshot, frame, self.lockstep.elapsed_ms[-1], map_delta,
                                      held.colors if keyframe_colors else None, held.color_copies if keyframe_colors else ()))
        self.times.add("log", 1e3 * (time.monotonic() - started))

    def _accept_optional(self, t_ns: int) -> bool:
        if self.worker is None or self.worker.has_optional_room():
            return True
        if self.first_overflow_ns is None:
            self.first_overflow_ns = t_ns
        return False

    def _submit(self, packet: Packet) -> None:
        if self.worker is None:
            self._writer.write(packet)
        else:
            queued: bool = self.worker.submit(packet, required=isinstance(packet, TrackedTelemetry))
            assert queued, "one producer reserved a telemetry slot before capture"

    def close(self) -> None:
        """Join only after tracking ends, including when tracking raises."""
        if self.worker is not None:
            worker = self.worker
            self.worker = None
            started: float = time.monotonic()
            worker.close()
            if self.timings is not None:
                self.timings.add("writer drain", 1e3 * (time.monotonic() - started))
            columns: ColumnLog = self.logger.columns
            columns.static_once(f"{STATS}/telemetry", lambda: rr.AnyValues(dropped_packets=worker.dropped))
            if self.first_overflow_ns is not None:
                columns.add(EVENTS, rr.TextLog.columns, self.logger.video_t_ns(self.first_overflow_ns),
                            text=f"Optional telemetry queue full · dropped {worker.dropped} packets")
            print(f"Telemetry queue: dropped {worker.dropped} packets", flush=True)

    def flushed(self) -> None:
        """After the estimator's flush: the final map (the flush made it current) at the last pose, and every row held."""
        self.close()
        diagnostics: StageDiagnostics | None = self.logger.diagnostics
        if diagnostics is not None and self.review_feed is not None:
            while (batch := self.lockstep.vio.take_stage_reviews()) is not None:
                self._writer.write(batch)
                if not batch.has_events:
                    break
            diagnostics.finish_reviews(self.review_feed)
        last_t_ns: int | None = self.last_tracked_ns
        if self.logger.diagnostics is None and last_t_ns is not None:
            final: _core.MapSnapshot | None = self.lockstep.vio.map_snapshot()
            if final is not None:
                self.logger.log_final_map(final, last_t_ns)
        self.bootstrap.log_new(self.lockstep.vio)
        self.logger.flush()

    def finish(self, final: Trajectory, map_result: _core.MapResult | None) -> None:
        """Once the final trajectory exists: its alignment to the ground truth and the global BA's keyframes, at its last
        pose; then every row held goes out.

        Args:
            final: The final trajectory on the estimator's clock (the raw VIO with the back end off).
            map_result: What :meth:`slam_rs._core.Vio.finish_map` returned; None with the back end off.
        """
        if len(final):
            self.logger.log_final_alignment(final)
            if map_result is not None:
                last_t_ns: int = int(final.t_ns[-1])
                t_ns: int = self.logger.video_t_ns(last_t_ns)
                if self.logger.diagnostics is not None:
                    snapshot: _core.MapSnapshot | None = self.lockstep.vio.map_snapshot()
                    if snapshot is not None:
                        self.logger.log_final_map(snapshot, last_t_ns)
                self.logger.columns.flush()
                log_map_result(map_result, self.logger.columns, t_ns, events=self.logger.diagnostics is not None)
        self.logger.columns.flush()

    def summary(self) -> str:
        """One line on what the stage did, for the end of a run; the run that tracked nothing still names its IMU-uncovered framesets."""
        unresolved: str = ""
        uncovered: list[int] = [drop.t_ns for drop in self.lockstep.dropped if drop.reason == DropReason.IMU_ENDED]
        if uncovered:
            unresolved = f", {len(uncovered)} FRAMESETS NEVER COVERED BY THE IMU at {uncovered}"
        elapsed_ms: list[float] = self.lockstep.elapsed_ms
        if not elapsed_ms:
            return f"vio: {self.lockstep.imu_samples} IMU samples pushed, nothing tracked{unresolved}"
        return (
            f"vio: {self.lockstep.imu_samples} IMU samples pushed, {len(elapsed_ms)} tracked, "
            f"{self.lockstep.retries} retries, {np.mean(elapsed_ms):.1f} ms per frameset "
            f"(median {np.median(elapsed_ms):.1f}, max {np.max(elapsed_ms):.1f})"
            f"{unresolved}"
        )


