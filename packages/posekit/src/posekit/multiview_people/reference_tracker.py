"""Causal multiview person tracking with a reference camera (MAMMA): bootstrap once, then forward-only.

YOLO + CLIP + epipolar identity run only at bootstrap and on a sparse re-detect cadence; every other tick only
propagates masks (:mod:`posekit.multiview_people.mask_engine`). The people are those the reference camera sees on the
first tick with a detection: nobody is added later, and one who was not matched in a camera then gets no mask there.
That suits a capture stage with a fixed cast, a live fit and pinhole cameras of one size. For open scenes use
:mod:`posekit.multiview_people.rig_tracker`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from jaxtyping import Float32, Float64, UInt8
from numpy import ndarray
from simplecv.camera_parameters import PinholeParameters

from posekit.models import DetectorConfig, YoloDetectorConfig
from posekit.multiview_people.detection import PersonDetections, PersonFinder, bbox_iou_xyxy
from posekit.multiview_people.mask_engine import LOST_TICKS_BEFORE_REPROMPT, MaskEngine, MaskEngineConfig
from posekit.multiview_people.reference_identity import (
    CLIP_WEIGHT,
    EPIPOLAR_WEIGHT,
    FeatureBank,
    assign_hungarian,
    continues_track,
    epipolar_score,
    fundamental_matrix,
    order_bootstrap_candidates,
    resolve_epipolar_px,
)
from posekit.multiview_people.tracks import CameraTracks, PersonPrompt

BOOTSTRAP_MIN_SCORE: float = 0.25
"""Minimum combined CLIP+epipolar score to accept a cross-camera bootstrap match."""
BANK_UPDATE_MIN_SCORE: float = 0.35
"""Minimum CLIP score to append a re-detect crop to the feature bank."""
ANCHOR_CONFLICT_IOU: float = 0.65
"""Re-detect prompts for two different subjects whose boxes overlap by >= this
are de-conflicted (suppress the lower-scoring one) — mirrors the original's
``anchor_conflict_iou`` so SAM2 is never prompted with two near-identical boxes
for two people during contact (prevents per-object memory poisoning)."""
REANCHOR_MIN_COVER: float = 0.5
"""A live track is re-anchored (and its CLIP bank fed) only from a re-detected box covering at least this fraction of
its own current box, and more than it covers any other live person's box (``reference_identity.continues_track``)."""


@dataclass(slots=True)
class TrackerConfig(MaskEngineConfig):
    """Reference-camera tracker configuration: the mask engine's options and the identity cadence."""

    detector: DetectorConfig = field(default_factory=YoloDetectorConfig)
    """posekit person detector for the bootstrap and re-detects (``posekit.models.DetectorConfig``: ``yolo``,
    ``rtdetr``, ``yolox``). YOLOv12-X by default (Pablo, 2026-11-21). RT-DETRv2-R50 re-detects faster (~20 vs ~45 ms
    for 4 cameras) and matches it on single-person clips, but at its 0.5 score threshold its weak background boxes
    join the bootstrap when the subject count is inferred, and the cross-camera matching scrambles people (MammaEval-D
    WestCoastSwing 0:240 PVE 227/218 mm vs 30/21 mm with YOLOv12-X). The detector config carries its own device."""
    expected_subjects: int | None = None
    """Number of people to track; ``None`` infers from bootstrap detections."""
    redetect_interval: int = 120
    """Ticks between routine YOLO+CLIP re-detect passes (bank refresh) while
    tracking a SINGLE subject. A re-detect also fires immediately whenever any
    track has been lost for ``LOST_TICKS_BEFORE_REPROMPT`` ticks, so this can
    stay slow (~1s/pass). Presets lower this (~45) to anchor more often."""
    redetect_interval_multi: int = 15
    """Routine re-detect cadence used AUTOMATICALLY whenever >1 subject is being
    tracked at runtime (decided from the live track count, not a configured
    count — so it works on arbitrary video). Matches the original's
    ``min_anchor_frame_gap``: dense geometric (epipolar) re-anchoring corrects
    contact-moment identity swaps before triangulation mixes the subjects."""
    reprompt_alive_on_routine: bool = True
    """On routine re-detect passes, re-prompt confidently-matched tracks even
    when they are not lost — anchor refresh, parity with the original DAG's
    ~22 anchors/camera. Corrects slow mask drift (e.g. a head/shoulder mask
    sliding off over the clip) that never triggers the empty-mask lost path."""


class MultiViewTracker:
    """Bootstrap-then-forward-only person tracker across synchronized cameras."""

    def __init__(self, cameras: list[PinholeParameters], config: TrackerConfig) -> None:
        """Load the models.

        Args:
            cameras: Calibration at the size of the frames that :meth:`step` gets; all cameras share one size.
            config: Models and cadence.
        """
        self.config: TrackerConfig = config
        self.cameras: list[PinholeParameters] = cameras
        self._k_matrices: list[Float64[ndarray, "3 3"]] = [np.asarray(cam.intrinsics.k_matrix, dtype=np.float64) for cam in cameras]
        height, width = cameras[0].intrinsics.height, cameras[0].intrinsics.width
        self.engine: MaskEngine = MaskEngine(len(cameras), (height, width), config)
        self.finder: PersonFinder = PersonFinder(config.detector, config.device)
        self.bank: FeatureBank = FeatureBank()
        self.bootstrapped: bool = False
        self._ticks_seen: int = 0
        # Per camera-pair geometry for epipolar identity transfer.
        self._sigma_px: float
        self._max_dist_px: float
        self._sigma_px, self._max_dist_px = resolve_epipolar_px(width, height)

    def _masks(self, frame_idx: int, frames: list[UInt8[torch.Tensor, "3 h w"]], boxes_per_cam: list[dict[int, Float32[ndarray, "4"]]]) -> list[CameraTracks]:
        prompts: list[dict[int, PersonPrompt]] = [{obj_id: PersonPrompt(box) for obj_id, box in boxes.items()} for boxes in boxes_per_cam]
        return self.engine.step(frame_idx, torch.stack(frames, dim=0), prompts)

    def _fundamental(self, source_idx: int, target_idx: int) -> Float64[ndarray, "3 3"] | None:
        k_src, k_tgt = self._k_matrices[source_idx], self._k_matrices[target_idx]
        return fundamental_matrix(k_src, self.cameras[source_idx].extrinsics.cam_T_world, k_tgt, self.cameras[target_idx].extrinsics.cam_T_world)

    # ── Bootstrap ───────────────────────────────────────────────────────────

    def _try_bootstrap(self, frame_idx: int, frames: list[UInt8[torch.Tensor, "3 h w"]]) -> list[CameraTracks]:
        detections: list[PersonDetections] = self.finder(frames)
        expected: int | None = self.config.expected_subjects

        def cam_quality(d: PersonDetections) -> float:
            if len(d) == 0:
                return 0.0
            quality: float = len(d) * float(d.scores.mean())
            if expected is not None and len(d) == expected:
                quality *= 1.5
            return quality

        ref_idx: int = int(np.argmax([cam_quality(d) for d in detections]))
        if expected is not None and max(len(d) for d in detections) > expected:
            # Bystanders in view (operators, a ball thrower on MammaEval): take
            # the camera that sees the most people so every candidate can be
            # ranked by where it stands, instead of trusting one camera's
            # most confident box.
            ref_idx = int(np.argmax([len(d) * float(d.scores.mean()) if len(d) else 0.0 for d in detections]))
        ref: PersonDetections = detections[ref_idx]
        if len(ref) == 0:
            return [{} for _ in self.cameras]

        n_subjects: int = min(len(ref), expected) if expected is not None else len(ref)
        ref_order: list[int] = [int(i) for i in np.argsort(-ref.scores)[:n_subjects]]
        if expected is not None and len(ref) > expected:
            # The capture subject is the person every camera sees, inside the camera ring.
            ref_order = order_bootstrap_candidates(
                ref_idx,
                ref.scores,
                [d.centers_xy1 for d in detections],
                self._k_matrices,
                [cam.extrinsics.cam_T_world for cam in self.cameras],
                self._sigma_px,
                self._max_dist_px,
                BOOTSTRAP_MIN_SCORE,
            )[:n_subjects]
        obj_ids: list[int] = list(range(n_subjects))

        ref_feats: Float32[torch.Tensor, "n d"] = ref.features[ref_order]
        for obj_id, row in zip(obj_ids, range(len(ref_order)), strict=True):
            self.bank.append(obj_id, ref_feats[row])
        ref_centers: Float32[ndarray, "n 3"] = ref.centers_xy1[ref_order]

        prompts_per_cam: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in self.cameras]
        for obj_id, det_row in zip(obj_ids, ref_order, strict=True):
            prompts_per_cam[ref_idx][obj_id] = ref.boxes_xyxy[det_row]

        for cam_idx, dets in enumerate(detections):
            if cam_idx == ref_idx or len(dets) == 0:
                continue
            det_feats: Float32[torch.Tensor, "m d"] = dets.features
            s_clip: Float32[ndarray, "k m"] = self.bank.similarity(det_feats)
            f_matrix: Float64[ndarray, "3 3"] | None = self._fundamental(ref_idx, cam_idx)
            combined: Float32[ndarray, "k m"] = s_clip.copy()
            if f_matrix is not None:
                s_epi: Float32[ndarray, "k m"] = np.zeros_like(s_clip)
                for row in range(n_subjects):
                    for col, center in enumerate(dets.centers_xy1):
                        s_epi[row, col] = epipolar_score(
                            f_matrix, ref_centers[row], center, self._sigma_px, self._max_dist_px
                        )
                combined = (CLIP_WEIGHT * s_clip + EPIPOLAR_WEIGHT * s_epi).astype(np.float32)
            matches: dict[int, int] = assign_hungarian(combined, min_score=BOOTSTRAP_MIN_SCORE)
            for row, col in matches.items():
                obj_id = obj_ids[row]
                prompts_per_cam[cam_idx][obj_id] = dets.boxes_xyxy[col]
                self.bank.append(obj_id, det_feats[col])

        self.bootstrapped = True
        return self._masks(frame_idx, frames, prompts_per_cam)

    # ── Steady state ───────────────────────────────────────────────────────

    def step(self, frame_idx: int, frames: list[UInt8[torch.Tensor, "3 h w"]]) -> list[CameraTracks]:
        """Process one synchronized tick; returns per-camera tracks."""
        if not self.bootstrapped:
            return self._try_bootstrap(frame_idx, frames)

        self._ticks_seen += 1
        if self.config.track_stride > 1 and self._ticks_seen % self.config.track_stride != 0 and self.engine.tracks is not None:
            return self.engine.tracks

        prompts_per_cam: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in self.cameras]
        any_lost: bool = any(
            ticks >= LOST_TICKS_BEFORE_REPROMPT for cam in self.engine.lost_ticks for ticks in cam.values()
        )
        # Adaptive cadence: re-anchor faster when tracking multiple subjects
        # (decided from the LIVE track count, so unknown-count / arbitrary video
        # auto-adapts — no configured subject count needed).
        interval: int = self.config.redetect_interval_multi if len(self.bank.obj_ids) > 1 else self.config.redetect_interval
        routine: bool = interval > 0 and frame_idx % interval == 0
        if any_lost or routine:
            prompts_per_cam = self._redetect(frames, reprompt_alive=routine and self.config.reprompt_alive_on_routine)
        return self._masks(frame_idx, frames, prompts_per_cam)

    def _reference_points(self) -> tuple[int | None, dict[int, Float32[ndarray, "3"]]]:
        """Pick a reference camera + each subject's epipolar reference point.

        Mirrors the bootstrap's cross-camera geometric tie for the steady-state
        re-detect: the reference point is each subject's CURRENT SAM2 mask
        centroid in the camera where all subjects are most clearly co-visible
        (largest min mask area). Single-subject (or no prior tracks) -> no tie.
        """
        obj_ids: list[int] = self.bank.obj_ids
        if self.engine.tracks is None or len(obj_ids) < 2:
            return None, {}
        best_idx: int | None = None
        best_min_area: float = -1.0
        for cam_idx, tracks in enumerate(self.engine.tracks):
            if not all(oid in tracks for oid in obj_ids):
                continue
            min_area: float = min(float(tracks[oid].mask.sum().item()) for oid in obj_ids)
            if min_area > best_min_area:
                best_min_area, best_idx = min_area, cam_idx
        if best_idx is None or best_min_area <= 0.0:
            return None, {}
        ref_points: dict[int, Float32[ndarray, "3"]] = {}
        for oid in obj_ids:
            ys, xs = torch.nonzero(self.engine.tracks[best_idx][oid].mask, as_tuple=True)
            ref_points[oid] = np.array([float(xs.float().mean()), float(ys.float().mean()), 1.0], dtype=np.float32)
        return best_idx, ref_points

    def _redetect(
        self, frames: list[UInt8[torch.Tensor, "3 h w"]], reprompt_alive: bool = False
    ) -> list[dict[int, Float32[ndarray, "4"]]]:
        """Sparse YOLO + CLIP + epipolar pass: refresh feature banks, re-prompt.

        Always re-prompts lost tracks. When ``reprompt_alive`` (a routine anchor
        pass), also re-prompts confidently-matched live tracks. Identity is tied
        across cameras geometrically (epipolar from the reference camera's mask
        centroids, weight 0.65 > CLIP 0.35) — CLIP alone flips obj0<->obj1 in one
        camera during contact since the two crops look near-identical, which our
        earlier per-camera-independent CLIP-only re-detect could not catch.
        """
        prompts_per_cam: list[dict[int, Float32[ndarray, "4"]]] = [{} for _ in self.cameras]
        obj_ids: list[int] = self.bank.obj_ids
        ref_idx: int | None
        ref_points: dict[int, Float32[ndarray, "3"]]
        ref_idx, ref_points = self._reference_points()
        for cam_idx, dets in enumerate(self.finder(frames)):
            lost: list[int] = [
                obj_id for obj_id, ticks in self.engine.lost_ticks[cam_idx].items() if ticks >= LOST_TICKS_BEFORE_REPROMPT
            ]
            if len(dets) == 0:
                continue
            det_feats: Float32[torch.Tensor, "m d"] = dets.features
            s_clip: Float32[ndarray, "k m"] = self.bank.similarity(det_feats)
            combined: Float32[ndarray, "k m"] = s_clip.copy()
            # Cross-camera geometric tie: score detections in this camera against
            # each subject's epipolar line from the reference camera's centroid.
            f_matrix: Float64[ndarray, "3 3"] | None = (
                self._fundamental(ref_idx, cam_idx) if ref_idx is not None and cam_idx != ref_idx else None
            )
            if f_matrix is not None:
                s_epi: Float32[ndarray, "k m"] = np.zeros_like(s_clip)
                for row, obj_id in enumerate(obj_ids):
                    ref_pt: Float32[ndarray, "3"] | None = ref_points.get(obj_id)
                    if ref_pt is None:
                        continue
                    for col, center in enumerate(dets.centers_xy1):
                        s_epi[row, col] = epipolar_score(f_matrix, ref_pt, center, self._sigma_px, self._max_dist_px)
                combined = (CLIP_WEIGHT * s_clip + EPIPOLAR_WEIGHT * s_epi).astype(np.float32)
            matches: dict[int, int] = assign_hungarian(combined, min_score=BOOTSTRAP_MIN_SCORE)
            # Conflict-IoU guard: never prompt two subjects onto overlapping boxes
            # (drop the lower combined-score one; it coasts on prior SAM2 memory).
            matched: list[tuple[int, int]] = list(matches.items())
            dropped: set[int] = set()
            for a in range(len(matched)):
                for b in range(a + 1, len(matched)):
                    ra, ca = matched[a]
                    rb, cb = matched[b]
                    if bbox_iou_xyxy(dets.boxes_xyxy[ca], dets.boxes_xyxy[cb]) >= ANCHOR_CONFLICT_IOU:
                        dropped.add(ra if combined[ra, ca] < combined[rb, cb] else rb)
            live: CameraTracks = self.engine.tracks[cam_idx] if self.engine.tracks is not None else {}
            for row, col in matches.items():
                if row in dropped:
                    continue
                obj_id: int = obj_ids[row]
                confident: bool = bool(s_clip[row, col] >= BANK_UPDATE_MIN_SCORE)
                if obj_id not in lost:
                    # A live track keeps its identity: only a box that continues it re-anchors it or feeds its bank.
                    own = live.get(obj_id)
                    others = [t.bbox_xyxy for oid, t in live.items() if oid != obj_id and oid not in lost and t.bbox_xyxy is not None]
                    if not continues_track(dets.boxes_xyxy[col], own.bbox_xyxy if own is not None else None, others, REANCHOR_MIN_COVER):
                        continue
                if confident:
                    self.bank.append(obj_id, det_feats[col])
                # Lost tracks always re-prompt; live tracks only on a confident
                # match during a routine anchor pass (a weak box would drag the
                # mask off the person).
                if obj_id in lost or (reprompt_alive and confident):
                    prompts_per_cam[cam_idx][obj_id] = dets.boxes_xyxy[col]
        return prompts_per_cam
