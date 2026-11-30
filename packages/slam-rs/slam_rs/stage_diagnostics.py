"""Columnar diagnostics for the named catalog layouts."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import rerun as rr
from jaxtyping import Float32, Float64, Int64, UInt8
from numpy import ndarray

from slam_rs import _core
from slam_rs.catalog_blueprints import AXIS_COLORS, EVENTS, MAP, STATS, VIO
from slam_rs.catalog_feed import Frameset, SegmentFeed
from slam_rs.columns import ColumnLog
from slam_rs.frontend_log import camera_entity, track_colors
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
        rr.TimeColumn("video_time", duration=times.astype("timedelta64[ns]")),
        rr.TimeColumn("slam_frame_index", sequence=selected),
    ]
    for feed_index, (position, stream) in enumerate(zip(feed.camera_positions, feed.video.streams, strict=True)):
        stamps: Int64[ndarray, " n"] = stream.t_ns[feed.index.frame_index[selected, feed_index]]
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
            rr.TimeColumn("video_time", duration=times[1:].astype("timedelta64[ns]")),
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
    loop_scene_frames: set[int] = field(default_factory=set)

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

    def input_imu(self, frameset: Frameset) -> None:
        """Show the samples the feed added and the lead available at the input."""
        t_ns: int = frameset.t_ns - self.cam_offset_ns
        count: int = len(frameset.imu)
        self.columns.add(f"{STATS}/input/imu_samples", rr.Scalars.columns, t_ns, scalars=count)
        if count:
            lead_ms: float = (int(frameset.imu.t_ns[-1]) - frameset.t_ns) * 1e-6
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
        connected, total = snapshot.cam0_support
        if total:
            self.columns.add(f"{STATS}/window/cam0_connected_fraction", rr.Scalars.columns, t_ns, scalars=connected / total)
        self.columns.add(f"{STATS}/window/vote_threshold", rr.Scalars.columns, t_ns, scalars=self.vote_threshold)
        if snapshot.took_keyframe:
            reason: str = "support vote" if snapshot.keyframe_vote else "requested or initialization"
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"Keyframe · {reason} · {connected}/{total} connected")
        if len(snapshot.marginalized):
            self.columns.add(f"{STATS}/window/events", rr.TextLog.columns, t_ns, text=f"Marginalized {len(snapshot.marginalized)} window frames")
        for stamp, reason in snapshot.evictions:
            self.columns.add(
                f"{STATS}/window/events", rr.TextLog.columns, t_ns,
                text=f"Evicted keyframe at {(stamp - self.cam_offset_ns) * 1e-9:.3f} s · {reason}",
            )
        for name, count in zip(("state_count", "pose_only_count", "frames_since_keyframe"), snapshot.window_counts, strict=True):
            self.columns.add(f"{STATS}/window/{name}", rr.Scalars.columns, t_ns, scalars=count)
        if (vel_bias := snapshot.vel_bias) is not None:
            for name, value in zip(("velocity_ms", "gyro_bias_rad_s", "accel_bias_ms2"), vel_bias, strict=True):
                path: str = f"{STATS}/vio/{name}"
                self.columns.static_once(path, lambda: rr.SeriesLines(names=["X", "Y", "Z"], colors=AXIS_COLORS))
                self.columns.add_batch(path, rr.Scalars.columns, t_ns, scalars=value)
        if (costs := snapshot.lm_cost_components) is not None:
            for name, value in zip(("visual_cost", "imu_cost", "prior_cost"), costs, strict=True):
                self.columns.add(f"{STATS}/vio/{name}", rr.Scalars.columns, t_ns, scalars=value)
        if snapshot.lm_iterations:
            self.columns.add(f"{STATS}/vio/lm_accepted_reduction", rr.Scalars.columns, t_ns, scalars=snapshot.lm_accepted_reduction)
        if (span := snapshot.imu_span) is not None:
            dt_ns, rotation, position, velocity, variance, predicted_translation, predicted_quaternion = span
            sigma_pos, sigma_rot, sigma_vel = np.sqrt(np.maximum(0, np.asarray(variance).reshape(3, 3).mean(axis=1)))
            self.columns.add(f"{STATS}/imu/span/dt_ms", rr.Scalars.columns, t_ns, scalars=dt_ns * 1e-6)
            for name, sigma in (("sigma_p_m", sigma_pos), ("sigma_rot_deg", np.rad2deg(sigma_rot)), ("sigma_v_ms", sigma_vel)):
                self.columns.add(f"{STATS}/imu/span/{name}", rr.Scalars.columns, t_ns, scalars=float(sigma))
            for name, value in (("delta_rot_deg", np.rad2deg(rotation)), ("delta_p_m", position), ("delta_v_ms", velocity)):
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

    def backend(self, snapshot: _core.MapSnapshot, cam_offset_ns: int) -> None:
        """Record loop and PGO event times even when the map is sampled coarsely."""
        previous_query: int | None = None
        episode_candidate: int | None = None
        times: Int64[ndarray, " k"] = snapshot.keyframe_t_ns
        poses: Float64[ndarray, "k 7"] = snapshot.keyframe_poses
        for (current, candidate), fused, (metres, degrees) in zip(snapshot.loop_edges, snapshot.loop_fused, snapshot.loop_drift, strict=True):
            t_ns: int = int(current) - cam_offset_ns
            self.loop_scene_frames.add(int(current))
            # Keep one event for consecutive revisits to the same stretch of the earlier pass.
            nearby: bool = (
                previous_query is not None and int(current) - previous_query < 2_000_000_000
                and episode_candidate is not None and abs(int(candidate) - episode_candidate) < 5_000_000_000
            )
            self.columns.add(f"{STATS}/loop/routine_revisit", rr.Scalars.columns, t_ns, scalars=float(nearby))
            if not nearby:
                outcome: str = "New loop closed" if fused else "New loop verified; no correction applied"
                self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"{outcome} · candidate {(int(candidate) - cam_offset_ns) * 1e-9:.3f} s")
                episode_candidate = int(candidate)
            previous_query = int(current)
            inds: Int64[ndarray, " 2"] = np.searchsorted(times, [current, candidate])
            pair: Float64[ndarray, "2 7"] = poses[inds]
            points: Float64[ndarray, "2 3"] = pair[:, :3]
            scene: str = f"{MAP}/loop_review/scene"
            for name, pose in zip(("query", "candidate"), pair, strict=True):
                path: str = f"{scene}/{name}"
                self.columns.static_once(path, lambda: rr.TransformAxes3D(0.12))
                self.columns.add(path, rr.Transform3D.columns, t_ns, translation=pose[:3], quaternion=pose[3:])
            self.columns.static_once(f"{scene}/pair", lambda: rr.Points3D.from_fields(radii=rr.Radius.ui_points(7), labels=["Query", "Candidate"],
                                                                                        colors=[[101, 171, 255], [255, 187, 89]]))
            self.columns.add_batch(f"{scene}/pair", rr.Points3D.columns, t_ns, positions=points)
            self.columns.static_once(f"{scene}/edge", lambda: rr.LineStrips3D.from_fields(colors=[242, 108, 226], radii=rr.Radius.ui_points(2)))
            self.columns.add_batch(f"{scene}/edge", rr.LineStrips3D.columns, t_ns, strips=[points])
            for metric, value in (("drift_m", metres), ("drift_deg", degrees)):
                self.columns.add(f"{STATS}/loop/{metric}", rr.Scalars.columns, t_ns, scalars=float(value))
        for current, _, moved, dropped, iterations in snapshot.pgo_runs:
            t_ns = int(current) - cam_offset_ns
            self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"PGO done · {moved} poses moved")
            for metric, count in (("moved", moved), ("dropped_edges", dropped), ("iterations", iterations)):
                self.columns.add(f"{STATS}/pgo/{metric}", rr.Scalars.columns, t_ns, scalars=int(count))

    def reviews(self, vio: _core.Vio, feed: SegmentFeed) -> None:
        """Pair solver evidence with the exact source frames selected by the feed."""
        first_verified: bool = True
        offset: int = feed.imu.cam_time_offset_ns
        loop_metrics: tuple[str, ...] = (
            "initial_matches", "island_matches", "pnp_inliers", "reprojection_matches", "reprojection_inliers",
        )
        for current, candidate, retrieved, counts, inliers, candidate_inliers in vio.loop_reviews():
            t_ns: int = current - offset
            self.columns.add(f"{STATS}/loop/retrieved", rr.Scalars.columns, t_ns, scalars=retrieved)
            for metric, count in zip(loop_metrics, counts, strict=True):
                self.columns.add(f"{STATS}/loop/{metric}", rr.Scalars.columns, t_ns, scalars=count)
            if candidate is None:
                continue
            if first_verified:
                self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text="First verified loop · inspect the evidence")
                first_verified = False
            for label, stamp, observations in (("query", current, inliers), ("candidate", candidate, candidate_inliers)):
                frame_index: int = int(np.searchsorted(feed.frame_t_ns, stamp))
                if frame_index == len(feed.frame_t_ns) or int(feed.frame_t_ns[frame_index]) != stamp:
                    continue
                for index, (camera, stream) in enumerate(zip(feed.camera_positions, feed.video.streams, strict=True)):
                    plane: str = f"{MAP}/loop_review/{label}/cam_{camera:02d}/pinhole"
                    source_index: int = int(feed.index.frame_index[frame_index, index])
                    source_stamp: int = int(stream.t_ns[source_index])
                    source: str = f"{camera_entity(camera)}/video"
                    self.columns.static_once(f"{plane}/video", lambda source=source: rr.VideoFrameReference.from_fields(video_reference=source))
                    self.columns.add(f"{plane}/video", rr.VideoFrameReference.columns, t_ns, timestamp=source_stamp)
                    if index == 0 and current in self.loop_scene_frames:
                        posed: str = f"{MAP}/loop_review/scene/{label}/cam_00/pinhole/video"
                        self.columns.static_once(posed, lambda source=source: rr.VideoFrameReference.from_fields(video_reference=source))
                        self.columns.add(posed, rr.VideoFrameReference.columns, t_ns, timestamp=source_stamp)
                    points: Float32[ndarray, "n 2"] = np.asarray(
                        [pixel for camera_index, pixel in observations if camera_index == index], dtype=np.float32,
                    ).reshape(-1, 2)
                    points *= np.float32(feed.profile.downscale)
                    self.columns.static_once(
                        f"{plane}/inliers", lambda: rr.Points2D.from_fields(colors=[125, 255, 103], radii=rr.Radius.ui_points(4), draw_order=20),
                    )
                    self.columns.add_batch(f"{plane}/inliers", rr.Points2D.columns, t_ns, positions=points)
        if first_verified:
            self.columns.add(EVENTS, rr.TextLog.columns, int(feed.frame_t_ns[0]) - offset, text="No loop verified in this run")

        pgo_reviews = vio.pgo_reviews()
        status: str = (
            f"Applied pose-graph solves in this recording: {len(pgo_reviews)}. Click a PGO done timestamp to inspect node motion."
            if pgo_reviews else "No pose-graph solve ran in this recording. Low-drift loops can fuse directly without a solve."
        )
        self.columns.static_once(f"{STATS}/pgo/status", lambda: rr.TextDocument(status))
        for current, before, after, edges, fixed, solve_ns in pgo_reviews:
            t_ns = current - offset
            before_xyz = np.asarray(before, dtype=np.float32)
            after_xyz = np.asarray(after, dtype=np.float32)
            prefix: str = f"{MAP}/pgo/event"
            colors = np.where(np.asarray(fixed)[:, None], [250, 203, 97], [101, 145, 205])
            self.columns.static_once(f"{prefix}/before", lambda: rr.Points3D.from_fields(colors=[160, 165, 176], radii=rr.Radius.ui_points(2)))
            self.columns.static_once(f"{prefix}/after", lambda: rr.Points3D.from_fields(radii=rr.Radius.ui_points(3)))
            self.columns.add_batch(f"{prefix}/before", rr.Points3D.columns, t_ns, positions=before_xyz)
            self.columns.add_batch(f"{prefix}/after", rr.Points3D.columns, t_ns, positions=after_xyz, colors=colors)
            edge_strips = after_xyz[np.asarray(edges, dtype=np.int64).reshape(-1, 2)]
            moving = np.any(np.abs(after_xyz - before_xyz) > 1e-6, axis=1)
            self.columns.static_once(f"{prefix}/edges", lambda: rr.LineStrips3D.from_fields(colors=[130, 132, 164], radii=rr.Radius.ui_points(1.5)))
            self.columns.static_once(f"{prefix}/corr", lambda: rr.Arrows3D.from_fields(colors=[226, 148, 239], radii=rr.Radius.ui_points(2)))
            self.columns.add_batch(f"{prefix}/edges", rr.LineStrips3D.columns, t_ns, strips=edge_strips)
            self.columns.add_batch(f"{prefix}/corr", rr.Arrows3D.columns, t_ns, origins=before_xyz[moving], vectors=(after_xyz - before_xyz)[moving])
            for name, value in (("nodes", len(before)), ("edges", len(edges)), ("wall_ms", solve_ns * 1e-6)):
                self.columns.add(f"{STATS}/pgo/{name}", rr.Scalars.columns, t_ns, scalars=value)

    def gba(self, result: _core.MapResult, t_ns: int) -> None:
        """Compare paired poses immediately before and after global BA."""
        if result.gba is None:
            if result.gba_failure is not None:
                self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"BA failed · {result.gba_failure}")
            return
        self.columns.add(EVENTS, rr.TextLog.columns, t_ns, text=f"BA done · {result.gba.termination}")
        self.columns.static_once(f"{MAP}/gba/before", lambda: rr.Points3D.from_fields(radii=0.012, colors=[150, 150, 165]))
        self.columns.add_batch(f"{MAP}/gba/before", rr.Points3D.columns, t_ns, positions=result.keyframe_poses_before_gba[:, :3])
