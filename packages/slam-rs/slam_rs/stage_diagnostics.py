"""Columnar diagnostics for the named catalog layouts."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import rerun as rr
from jaxtyping import Float32, Float64, Int64, UInt8
from numpy import ndarray

from slam_rs import _core
from slam_rs.catalog_feed import SegmentFeed
from slam_rs.columns import ColumnLog
from slam_rs.frontend_log import camera_entity, track_colors
from slam_rs.rig import TIMELINE
from slam_rs.stage_schema import AXIS_COLORS, EVENTS, MAP, STATS, VIO
from slam_rs.tracking import DroppedFrameset

TAIL_PERIOD_NS = 100_000_000
TAIL_LENGTH = 6
TAIL_TRACKS = 96


def log_input_index(recording: rr.RecordingStream, feed: SegmentFeed, stop_ns: int | None, max_framesets: int | None) -> None:
    """Expose the selected source stamps without rereading video sample bytes."""
    selected: Int64[ndarray, " n"] = np.arange(0, len(feed.frame_t_ns), feed.frame_stride, dtype=np.int64)
    if stop_ns is not None:
        selected = selected[feed.frame_t_ns[selected] <= stop_ns]
    if max_framesets is not None:
        selected = selected[:max_framesets]
    times: Int64[ndarray, " n"] = feed.frame_t_ns[selected] - feed.imu.cam_time_offset_ns
    index: list[rr.TimeColumn] = [
        rr.TimeColumn(TIMELINE, duration=times.astype("timedelta64[ns]")),
        rr.TimeColumn("slam_frame_index", sequence=selected),
    ]
    member_times: Int64[ndarray, "n c"] = feed.member_timestamps(feed.frame_t_ns[selected])
    for feed_index, position in enumerate(feed.camera_positions):
        stamps: Int64[ndarray, " n"] = member_times[:, feed_index]
        plane: str = camera_entity(position)
        ref: str = f"{plane}/slam_sync_video"
        recording.log(ref, rr.VideoFrameReference.from_fields(video_reference=f"{plane}/video"), static=True)
        recording.send_columns(ref, indexes=index, columns=rr.VideoFrameReference.columns(timestamp=stamps))
        recording.send_columns(
            f"{STATS}/input/cam_{position:02d}/skew_ms", indexes=index,
            columns=rr.Scalars.columns(scalars=(stamps - times) * 1e-6),
        )
    recording.send_columns(
        f"{STATS}/input/frameset_interval_ms",
        indexes=[
            rr.TimeColumn(TIMELINE, duration=times[1:].astype("timedelta64[ns]")),
            rr.TimeColumn("slam_frame_index", sequence=selected[1:]),
        ],
        columns=rr.Scalars.columns(scalars=np.diff(times) * 1e-6),
    )


@dataclass(slots=True)
class StageDiagnostics:
    """State retained only while writing a full stage layer."""

    columns: ColumnLog
    vote_threshold: float
    cam_offset_ns: int
    tails: dict[int, dict[int, deque[Float32[ndarray, " 2"]]]] = field(default_factory=dict)
    next_tail_ns: int | None = None
    color_keyframes: int = 0
    color_bytes: int = 0
    color_copy_ms: float = 0.0
    first_verified: bool = True
    previous_query: int | None = None
    episode_candidate: int | None = None
    pgo_solves: int = 0
    reviews_dropped: int = 0

    def input_drops(self, dropped: Sequence[DroppedFrameset], feed: SegmentFeed) -> None:
        """Show the bounds and size of each contiguous run of rejected input frames."""
        stamps: Int64[ndarray, " n"] = np.asarray([drop.t_ns - feed.export_offset_ns for drop in dropped], dtype=np.int64)
        frames: Int64[ndarray, " n"] = np.searchsorted(feed.frame_t_ns, stamps)
        start: int = 0
        for end in range(1, len(dropped) + 1):
            if end < len(dropped) and dropped[end].reason == dropped[start].reason and frames[end] - frames[end - 1] == feed.frame_stride:
                continue
            t_ns: int = int(stamps[start]) - self.cam_offset_ns
            span_s: float = float(stamps[end - 1] - stamps[start]) * 1e-9
            count: int = end - start
            noun: str = "frameset" if count == 1 else "framesets"
            self.columns.add(f"{STATS}/input/events", rr.TextLog.columns, t_ns, text=f"{dropped[start].reason} · {count} {noun} · {span_s:.3f} s span")
            start = end

    def input_imu(self, input_ns: int, count: int, last_sample_ns: int | None) -> None:
        """Show the samples the feed added and the lead available at the input."""
        t_ns: int = input_ns - self.cam_offset_ns
        self.columns.add(f"{STATS}/input/imu_samples", rr.Scalars.columns, t_ns, scalars=count)
        if last_sample_ns is not None:
            lead_ms: float = (last_sample_ns - input_ns) * 1e-6
            self.columns.add(f"{STATS}/input/imu_lead_ms", rr.Scalars.columns, t_ns, scalars=lead_ms)

    def frontend(
        self, frame: _core.FlowFrame, index: int, camera: int, ids: Int64[ndarray, " n"],
        points: Float32[ndarray, "n 2"], camera0_new_ids: Int64[ndarray, " n0"], t_ns: int,
    ) -> UInt8[ndarray, "n 3"]:
        """Show accepted detections and matches and sample same-camera histories."""
        new_count: int = frame.num_new(index)
        new_ids: Int64[ndarray, " m"] = ids[len(ids) - new_count :]
        matched = np.isin(new_ids, camera0_new_ids) if index else np.zeros(new_count, dtype=np.bool_)
        counts = (new_count - int(matched.sum()), len(ids) - new_count, int(matched.sum()))
        state_colors: UInt8[ndarray, "n 3"] = np.full((len(ids), 3), [100, 181, 255], dtype=np.uint8)
        state_colors[len(ids) - new_count :] = np.where(matched[:, None], [119, 240, 137], [255, 218, 107])
        plane: str = camera_entity(camera)
        for metric, value, color in zip(("detected", "retained", "stereo_accepted"), counts, ((255, 218, 107), (100, 181, 255), (119, 240, 137)), strict=True):
            series: str = f"{STATS}/frontend/cam_{camera:02d}/{metric}"
            self.columns.static_once(series, lambda metric=metric, color=color: rr.SeriesLines(names=metric, colors=color))
            self.columns.add(series, rr.Scalars.columns, t_ns, scalars=value)

        old: dict[int, deque[Float32[ndarray, " 2"]]] = self.tails.get(camera, {})
        active: dict[int, deque[Float32[ndarray, " 2"]]] = {}
        for track_id, point in zip(ids[:TAIL_TRACKS].tolist(), points[:TAIL_TRACKS], strict=True):
            track: deque[Float32[ndarray, " 2"]] = old.get(track_id) or deque(maxlen=TAIL_LENGTH)
            track.append(point.copy())
            active[track_id] = track
        self.tails[camera] = active
        if self.next_tail_ns is None or t_ns >= self.next_tail_ns:
            visible: list[int] = [track_id for track_id, track in active.items() if len(track) > 1]
            self.columns.add_batch(
                f"{plane}/slam_tracks", rr.LineStrips2D.columns, t_ns,
                strips=[np.stack(active[track_id]) for track_id in visible],
                colors=track_colors(np.asarray(visible, dtype=np.int64)),
            )
            if index + 1 == frame.camera_count:
                self.next_tail_ns = t_ns + TAIL_PERIOD_NS if self.next_tail_ns is None else (
                    self.next_tail_ns + ((t_ns - self.next_tail_ns) // TAIL_PERIOD_NS + 1) * TAIL_PERIOD_NS
                )
        return state_colors

    def estimator(self, snapshot: _core.VioSnapshot, t_ns: int, solved: Float64[ndarray, " 7"]) -> None:
        """Emit the numerical terms the solve actually used."""
        stage: _core.EstimatorReview | None = snapshot.stage
        if stage is None:
            return
        connected, total = stage.connected, stage.total
        if total:
            self.columns.add(f"{STATS}/window/cam0_connected_fraction", rr.Scalars.columns, t_ns, scalars=connected / total)
        self.columns.add(f"{STATS}/window/vote_threshold", rr.Scalars.columns, t_ns, scalars=self.vote_threshold)
        if snapshot.took_keyframe:
            reason: str = "support vote" if snapshot.keyframe_vote else "requested or initialization"
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"Keyframe · {reason} · {connected}/{total} connected")
        marginalized: int = len(snapshot.marginalized)
        if marginalized:
            self.columns.add(f"{STATS}/window/events", rr.TextLog.columns, t_ns, text=f"Marginalized {marginalized} window frames")
        for eviction in stage.evictions:
            self.columns.add(
                f"{STATS}/window/events", rr.TextLog.columns, t_ns,
                text=f"Evicted keyframe at {(eviction.frame - self.cam_offset_ns) * 1e-9:.3f} s · {eviction.reason}",
            )
        for name, count in (("state_count", stage.state_count), ("pose_only_count", stage.pose_only_count), ("frames_since_keyframe", stage.frames_since_keyframe)):
            self.columns.add(f"{STATS}/window/{name}", rr.Scalars.columns, t_ns, scalars=count)
        if (nav := stage.navigation) is not None:
            for name, value in (("velocity_ms", nav.velocity), ("gyro_bias_rad_s", nav.gyro_bias), ("accel_bias_ms2", nav.accel_bias)):
                path: str = f"{STATS}/vio/{name}"
                self.columns.static_once(path, lambda: rr.SeriesLines(names=["X", "Y", "Z"], colors=AXIS_COLORS))
                self.columns.add_batch(path, rr.Scalars.columns, t_ns, scalars=value)
        if (costs := stage.lm_costs) is not None:
            for name, value in (("visual_cost", costs.visual), ("imu_cost", costs.imu), ("prior_cost", costs.prior)):
                self.columns.add(f"{STATS}/vio/{name}", rr.Scalars.columns, t_ns, scalars=value)
        if snapshot.lm_iterations:
            self.columns.add(f"{STATS}/vio/lm_accepted_reduction", rr.Scalars.columns, t_ns, scalars=stage.lm_accepted_reduction)
        if (span := stage.imu) is not None:
            predicted_translation, predicted_quaternion = span.predicted_translation, span.predicted_quaternion
            sigma_pos, sigma_rot, sigma_vel = np.sqrt(np.maximum(0, np.asarray(span.variance).reshape(3, 3).mean(axis=1)))
            self.columns.add(f"{STATS}/imu/span/dt_ms", rr.Scalars.columns, t_ns, scalars=span.dt_ns * 1e-6)
            for name, sigma in (("sigma_p_m", sigma_pos), ("sigma_rot_deg", np.rad2deg(sigma_rot)), ("sigma_v_ms", sigma_vel)):
                self.columns.add(f"{STATS}/imu/span/{name}", rr.Scalars.columns, t_ns, scalars=float(sigma))
            for name, value in (("delta_rot_deg", np.rad2deg(span.delta_rotation)), ("delta_p_m", span.delta_position), ("delta_v_ms", span.delta_velocity)):
                path = f"{STATS}/imu/span/{name}"
                self.columns.static_once(path, lambda: rr.SeriesLines(names=["X", "Y", "Z"], colors=AXIS_COLORS))
                self.columns.add_batch(path, rr.Scalars.columns, t_ns, scalars=value)
            self.columns.add(
                f"{VIO}/imu_prediction/rig", rr.Transform3D.columns, t_ns,
                translation=predicted_translation, quaternion=predicted_quaternion,
            )
            distance_cm: float = float(np.linalg.norm(solved[:3] - predicted_translation)) * 100
            dot: float = float(np.clip(abs(np.dot(solved[3:], predicted_quaternion)), 0, 1))
            self.columns.add(f"{STATS}/imu/prediction_error_cm", rr.Scalars.columns, t_ns, scalars=distance_cm)
            self.columns.add(f"{STATS}/imu/prediction_error_deg", rr.Scalars.columns, t_ns, scalars=float(np.rad2deg(2 * np.arccos(dot))))

    def review_batch(self, batch: _core.ReviewBatch, feed: SegmentFeed) -> None:
        """Write one bounded batch while its source poses and pixels still agree."""
        self.pgo_solves = batch.pgo_solves
        self.reviews_dropped = batch.dropped
        for review in batch.loops:
            self._loop(review, feed)
        for review in batch.pgo:
            self._pgo(review)

    def finish_reviews(self, feed: SegmentFeed) -> None:
        """Write totals independently of the graph samples the queue could keep."""
        t_ns: int = int(feed.frame_t_ns[0]) - self.cam_offset_ns
        if self.first_verified and not self.reviews_dropped:
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text="No loop verified in this run")
        if self.reviews_dropped:
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"Backend telemetry queue full · dropped {self.reviews_dropped} reviews")
        self.columns.static_once(f"{STATS}/backend_telemetry", lambda: rr.AnyValues(dropped_reviews=self.reviews_dropped))
        status: str = (
            f"Applied pose-graph solves in this recording: {self.pgo_solves}. Click a PGO done timestamp to inspect node motion."
            if self.pgo_solves else "No pose-graph solve ran in this recording. Low-drift loops can fuse directly without a solve."
        )
        self.columns.static_once(f"{STATS}/pgo/status", lambda: rr.TextDocument(status))

    def _loop(self, review: _core.LoopReview, feed: SegmentFeed) -> None:
        t_ns: int = review.current - self.cam_offset_ns
        self.columns.add(f"{STATS}/loop/retrieved", rr.Scalars.columns, t_ns, scalars=review.retrieved)
        candidate: _core.CandidateReview | None = review.candidate
        if candidate is None:
            return
        metrics: tuple[tuple[str, int], ...] = (
            ("initial_matches", candidate.initial_matches), ("island_matches", candidate.island_matches), ("pnp_inliers", candidate.pnp_inliers),
            ("reprojection_matches", candidate.reprojection_matches), ("reprojection_inliers", candidate.reprojection_inliers),
        )
        for metric, count in metrics:
            self.columns.add(f"{STATS}/loop/{metric}", rr.Scalars.columns, t_ns, scalars=count)
        self.columns.add(f"{STATS}/loop/candidate", rr.TextLog.columns, t_ns,
                         text=f"Candidate {(candidate.frame - self.cam_offset_ns) * 1e-9:.3f} s · {candidate.gate}")
        self.columns.add(f"{STATS}/loop/candidate", rr.AnyValues.columns, t_ns, candidate_frame_ns=candidate.frame, gate=candidate.gate)
        verified: _core.VerifiedLoop | None = review.verified
        if verified is None:
            return
        if self.first_verified:
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text="First verified loop · inspect the evidence")
            self.first_verified = False
        nearby: bool = (
            self.previous_query is not None and review.current - self.previous_query < 2_000_000_000
            and self.episode_candidate is not None and abs(candidate.frame - self.episode_candidate) < 5_000_000_000
        )
        self.columns.add(f"{STATS}/loop/routine_revisit", rr.Scalars.columns, t_ns, scalars=float(nearby))
        if not nearby:
            outcome: str = "New loop verified; no correction applied" if verified.outcome == "needs_pgo" else "New loop closed"
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"{outcome} · candidate {(candidate.frame - self.cam_offset_ns) * 1e-9:.3f} s")
            self.episode_candidate = candidate.frame
        self.previous_query = review.current
        self.columns.add(f"{STATS}/loop/drift_m", rr.Scalars.columns, t_ns, scalars=verified.drift_m)
        self.columns.add(f"{STATS}/loop/drift_deg", rr.Scalars.columns, t_ns, scalars=verified.drift_deg)

        scene: str = f"{MAP}/loop_review/scene"
        pair: Float64[ndarray, "2 7"] = np.array([verified.query_pose, verified.candidate_pose], dtype=np.float64)
        points: Float64[ndarray, "2 3"] = pair[:, :3]
        self.columns.static_once(f"{scene}/pair", lambda: rr.Points3D.from_fields(radii=rr.Radius.ui_points(7), labels=["Query", "Candidate"],
                                                                                colors=[[101, 171, 255], [255, 187, 89]]))
        self.columns.add_batch(f"{scene}/pair", rr.Points3D.columns, t_ns, positions=points)
        self.columns.static_once(f"{scene}/edge", lambda: rr.LineStrips3D.from_fields(colors=[242, 108, 226], radii=rr.Radius.ui_points(2)))
        self.columns.add_batch(f"{scene}/edge", rr.LineStrips3D.columns, t_ns, strips=[points])
        member_times: Int64[ndarray, "2 c"] = feed.member_timestamps(np.array([review.current, candidate.frame], dtype=np.int64))
        for label, pose, stamps, observations in zip(
            ("query", "candidate"), pair, member_times, (verified.query_pixels, verified.candidate_pixels), strict=True,
        ):
            posed: str = f"{scene}/{label}"
            self.columns.static_once(posed, lambda: rr.TransformAxes3D(0.12))
            self.columns.add(posed, rr.Transform3D.columns, t_ns, translation=pose[:3], quaternion=pose[3:])
            for index, (camera, stamp) in enumerate(zip(feed.camera_positions, stamps, strict=True)):
                plane: str = f"{MAP}/loop_review/{label}/cam_{camera:02d}/pinhole"
                source: str = f"{camera_entity(camera)}/video"
                self._video_reference(f"{plane}/video", source, t_ns, int(stamp))
                if index == 0:
                    self._video_reference(f"{posed}/cam_00/pinhole/video", source, t_ns, int(stamp))
                pixels: Float32[ndarray, "n 2"] = np.asarray(
                    [pixel.xy for pixel in observations if pixel.camera == index], dtype=np.float32,
                ).reshape(-1, 2)
                pixels *= np.float32(feed.profile.downscale)
                self.columns.static_once(
                    f"{plane}/inliers", lambda: rr.Points2D.from_fields(colors=[125, 255, 103], radii=rr.Radius.ui_points(4), draw_order=20),
                )
                self.columns.add_batch(f"{plane}/inliers", rr.Points2D.columns, t_ns, positions=pixels)

    def _video_reference(self, path: str, source: str, t_ns: int, stamp: int) -> None:
        self.columns.static_once(path, lambda: rr.VideoFrameReference.from_fields(video_reference=source))
        self.columns.add(path, rr.VideoFrameReference.columns, t_ns, timestamp=stamp)

    def _pgo(self, review: _core.PgoReview) -> None:
        t_ns: int = review.current - self.cam_offset_ns
        self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"PGO done · {review.moved} poses moved")
        before_xyz: Float32[ndarray, "n 3"] = np.asarray(review.before, dtype=np.float32)
        after_xyz: Float32[ndarray, "n 3"] = np.asarray(review.after, dtype=np.float32)
        prefix: str = f"{MAP}/pgo/event"
        colors = np.where(np.asarray(review.fixed)[:, None], [250, 203, 97], [101, 145, 205])
        self.columns.static_once(f"{prefix}/before", lambda: rr.Points3D.from_fields(colors=[160, 165, 176], radii=rr.Radius.ui_points(2)))
        self.columns.static_once(f"{prefix}/after", lambda: rr.Points3D.from_fields(radii=rr.Radius.ui_points(3)))
        self.columns.add_batch(f"{prefix}/before", rr.Points3D.columns, t_ns, positions=before_xyz)
        self.columns.add_batch(f"{prefix}/after", rr.Points3D.columns, t_ns, positions=after_xyz, colors=colors)
        edge_strips = after_xyz[np.asarray(review.edges, dtype=np.int64).reshape(-1, 2)]
        moving = np.any(np.abs(after_xyz - before_xyz) > 1e-6, axis=1)
        self.columns.static_once(f"{prefix}/edges", lambda: rr.LineStrips3D.from_fields(colors=[130, 132, 164], radii=rr.Radius.ui_points(1.5)))
        self.columns.static_once(f"{prefix}/corr", lambda: rr.Arrows3D.from_fields(colors=[226, 148, 239], radii=rr.Radius.ui_points(2)))
        self.columns.add_batch(f"{prefix}/edges", rr.LineStrips3D.columns, t_ns, strips=edge_strips)
        self.columns.add_batch(f"{prefix}/corr", rr.Arrows3D.columns, t_ns, origins=before_xyz[moving], vectors=(after_xyz - before_xyz)[moving])
        for name, value in (
            ("moved", review.moved), ("dropped_edges", review.dropped_edges), ("iterations", review.iterations),
            ("nodes", review.total_nodes), ("edges", review.total_edges), ("wall_ms", review.solve_ns * 1e-6),
        ):
            self.columns.add(f"{STATS}/pgo/{name}", rr.Scalars.columns, t_ns, scalars=value)
