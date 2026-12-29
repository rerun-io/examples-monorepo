"""Automatic multi-view people segmentation: synchronized frames of calibrated cameras in, one id image per camera out.

Every ``detect_every`` frames a person detector and an appearance encoder look at all cameras, and
:class:`~posekit.multiview_people.rig_identity.RigIdentity` decides who is who; in between, the mask engine propagates every
person's mask. No person count, no reference camera, no clicks. People may enter, leave and return at any time, cameras
may differ in size, and one camera alone works too.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F
from jaxtyping import Bool, Float32, Float64, UInt8
from numpy import ndarray
from torch import Tensor

from posekit.models import YoloDetectorConfig
from posekit.multiview_people.detection import PersonDetections, PersonDetectorConfig, PersonFinder
from posekit.multiview_people.lens import RigCamera, unproject_pixels
from posekit.multiview_people.mask_engine import MaskEngine, MaskEngineConfig
from posekit.multiview_people.rays import RayFan, box_fan, meeting_point
from posekit.multiview_people.rig_identity import IdentityPlan, LiveFans, Overlap, RigIdentity, RigIdentityConfig, Sighting, box_overlap
from posekit.multiview_people.tracks import PersonPrompt

OVERLAP_PX: int = 128
"""Side of the masks compared with the detector's masks."""
TWIN_IOU: float = 0.5
"""Two masks of one camera that overlap this much lie on one body."""
BORDER_PX: int = 3
"""A box this close to the frame border counts as cut."""
MAX_PEOPLE: int = 255
"""Ids an id image can hold (uint8, 0 = background)."""


@dataclass(slots=True)
class RigTrackerConfig:
    """Automatic multi-view people segmentation."""

    detector: PersonDetectorConfig = field(default_factory=YoloDetectorConfig)
    """Person detector. SAM 3 also gives masks, which start people apart whose boxes coincide."""
    detect_every: int = 10
    """Frames between two detection passes. A person who enters has no mask until the next one."""
    identity: RigIdentityConfig = field(default_factory=RigIdentityConfig)
    """Gates of the identity decisions."""
    masks: MaskEngineConfig = field(default_factory=lambda: MaskEngineConfig(hypothesis="best", transient_hold=False, graph_capture="lazy"))
    """Mask model. The hold of a collapsed mask is off: it would show a stale mask when a person is suddenly hidden."""
    engine_px: int = 512
    """Side of the square the mask model sees: its own input size. It resizes any frame to that square itself, so the
    stretch loses nothing, and cameras of any size and shape share one batch."""


@dataclass(frozen=True, slots=True)
class PersonView:
    """One person in one camera and frame."""

    box_xyxy: Float32[ndarray, "4"]
    """Box of the mask, in the camera's pixels."""
    score: float
    """Mask confidence: the mask model's predicted IoU."""


@dataclass(frozen=True, slots=True)
class FramePeople:
    """All people of one synchronized frame."""

    frame: int
    """Frame index."""
    id_images: list[UInt8[Tensor, "_h _w"]]
    """Per camera, the person of each pixel at the size of its frame: 0 background, person id + 1 otherwise."""
    views: list[dict[int, PersonView]]
    """Per camera, the people with a mask, by person id."""
    positions: dict[int, Float64[ndarray, "3"]]
    """World position (centre of the body, metres) of the people whom two or more cameras see."""


@dataclass(slots=True)
class Evidence:
    """How well the detector supports one person, over the detection passes of a clip."""

    chances: int = 0
    """Camera images, on detection passes, in which the person has a mask or a detection."""
    hits: int = 0
    """Those with a detection of the person."""
    score_sum: float = 0.0
    """Sum of the detections' confidences."""
    cameras: set[int] = field(default_factory=set)
    """Cameras with at least one detection."""


class RigPeopleTracker:
    """Masks and ids of all people in a set of synchronized cameras."""

    def __init__(self, n_cameras: int, config: RigTrackerConfig) -> None:
        """Load the models."""
        self.config: RigTrackerConfig = config
        self.device: str = config.masks.device
        self.engine: MaskEngine = MaskEngine(n_cameras, (config.engine_px, config.engine_px), config.masks)
        self.finder: PersonFinder = PersonFinder(config.detector, self.device)
        self.identity: RigIdentity = RigIdentity(config.identity)
        self.joined: dict[int, int] = {}
        """Ids of earlier frames that turned out to be another person: ``{later id: first id}``."""
        self.evidence: dict[int, Evidence] = {}
        """What the detector says about each person."""
        self._frames_seen: int = 0

    def reset(self, n_cameras: int | None = None) -> None:
        """Start a new clip, with another number of cameras if given; the models stay loaded."""
        self.engine.reset(n_cameras)
        self.identity = RigIdentity(self.config.identity)
        self.joined = {}
        self.evidence = {}
        self._frames_seen = 0

    @torch.inference_mode()
    def step(self, frames: Sequence[UInt8[Tensor, "3 _h _w"]], cameras: Sequence[RigCamera | None]) -> FramePeople:
        """Segment the people of the next synchronized frame.

        Args:
            frames: One RGB frame per camera on the device, of any sizes.
            cameras: Their calibration at the frames' sizes, with this frame's poses (a rig may move); None for a camera
                without one. Its people can only be matched to other cameras by look.

        Returns:
            Id images, boxes and positions.

        Raises:
            ValueError: If none of several cameras is calibrated, or a clip holds more than 255 people.
        """
        if len(frames) > 1 and all(camera is None for camera in cameras):
            raise ValueError(f"{len(frames)} cameras need a calibration: ids are matched between cameras in 3D")
        squares: UInt8[Tensor, "c 3 s s"] = torch.stack([_to_square(frame, self.config.engine_px) for frame in frames])
        prompts: list[dict[int, PersonPrompt]] = [{} for _ in frames]
        if self._frames_seen % self.config.detect_every == 0:
            prompts = self._detect(frames, cameras)
        self.engine.step(self._frames_seen, squares, prompts)
        result: FramePeople = self._compose(frames, cameras)
        self._frames_seen += 1
        return result

    # ── Detection ticks ────────────────────────────────────────────────────

    def _live_boxes(self, frames: Sequence[UInt8[Tensor, "3 _h _w"]]) -> list[dict[int, Float32[ndarray, "4"]]]:
        """Per camera, the pixel box of every non-empty mask of the last engine step."""
        boxes: list[dict[int, Float32[ndarray, "4"]]] = []
        for frame, tracks in zip(frames, self.engine.tracks or [{} for _ in frames], strict=True):
            scale: Float32[ndarray, "4"] = np.array([frame.shape[2], frame.shape[1]] * 2, dtype=np.float32) / self.config.engine_px
            # The engine's far corner is the last mask pixel.
            boxes.append({i: (t.bbox_xyxy + np.array([0, 0, 1, 1], np.float32)) * scale for i, t in tracks.items() if t.bbox_xyxy is not None})
        return boxes

    def _fan(self, box: Float32[ndarray, "4"], frame: UInt8[Tensor, "3 _h _w"], camera: RigCamera | None) -> RayFan | None:
        """World rays of a box; None without calibration."""
        if camera is None:
            return None
        height, width = frame.shape[1], frame.shape[2]
        cut: bool = bool(box[0] <= BORDER_PX or box[1] <= BORDER_PX or box[2] >= width - BORDER_PX or box[3] >= height - BORDER_PX)
        world_T_cam: Float64[ndarray, "4 4"] = np.asarray(camera.extrinsics.world_T_cam, dtype=np.float64)
        return box_fan(box.astype(np.float64), lambda pixels: unproject_pixels(camera, pixels), world_T_cam, cut=cut)

    def _find(self, frames: Sequence[UInt8[Tensor, "3 _h _w"]]) -> list[PersonDetections]:
        """Detections per camera; cameras of one size share a batch."""
        found: dict[int, PersonDetections] = {}
        for size in dict.fromkeys(tuple(frame.shape) for frame in frames):
            members: list[int] = [i for i, frame in enumerate(frames) if tuple(frame.shape) == size]
            found |= dict(zip(members, self.finder([frames[i] for i in members]), strict=True))
        return [found[i] for i in range(len(frames))]

    def _detect(self, frames: Sequence[UInt8[Tensor, "3 _h _w"]], cameras: Sequence[RigCamera | None]) -> list[dict[int, PersonPrompt]]:
        """Find people in all cameras, decide who they are, and turn that into prompts."""
        live: list[dict[int, Float32[ndarray, "4"]]] = self._live_boxes(frames)
        fans: LiveFans = [
            {i: self._fan(box, frames[c], cameras[c]) for i, box in boxes.items()} for c, boxes in enumerate(live)
        ]
        sightings: list[Sighting] = []
        masks: list[Bool[Tensor, "s s"] | None] = []
        for camera, detections in enumerate(self._find(frames)):
            squares: Bool[Tensor, "n s s"] | None = None if detections.masks is None else _masks_to_square(detections.masks, self.config.engine_px)
            overlaps: list[dict[int, Overlap]] = self._overlaps(camera, live[camera], detections.boxes_xyxy, squares)
            looks: Float32[ndarray, "n d"] = F.normalize(detections.features, dim=1).numpy()
            for row in range(len(detections)):
                box: Float32[ndarray, "4"] = detections.boxes_xyxy[row]
                fan: RayFan | None = self._fan(box, frames[camera], cameras[camera])
                sightings.append(
                    Sighting(camera=camera, box_xyxy=box, score=float(detections.scores[row]), fan=fan, appearance=looks[row], overlaps=overlaps[row])
                )
                masks.append(None if squares is None else squares[row])
        plan: IdentityPlan = self.identity.update(self._frames_seen, sightings, fans, self._twins(live))
        if self.identity.people and max(self.identity.people) >= MAX_PEOPLE:
            raise ValueError(f"more than {MAX_PEOPLE} people in one clip: an id image holds uint8 ids")
        self._count_evidence(sightings, live, plan)
        for later, first in plan.joined.items():
            self.joined = {i: first if to == later else to for i, to in self.joined.items()} | {later: first}
        for camera, person_id in plan.released:
            self.engine.forget(camera, person_id)
        prompts: list[dict[int, PersonPrompt]] = [{} for _ in frames]
        for row, person_id in plan.assigned.items():
            camera = sightings[row].camera
            holds: bool = person_id in live[camera] and (camera, person_id) not in plan.released
            if holds and row in plan.crowded and masks[row] is None:
                continue  # one box for two people in contact: the mask memory knows better
            height, width = frames[camera].shape[1], frames[camera].shape[2]
            scale: Float32[ndarray, "4"] = self.config.engine_px / np.array([width, height, width, height], dtype=np.float32)
            prompts[camera][person_id] = PersonPrompt(box_xyxy=sightings[row].box_xyxy * scale, mask=masks[row])
        # The masks of a joined id would go on as a second person.
        for later in plan.joined:
            for camera in range(len(frames)):
                self.engine.forget(camera, later)
        return prompts

    def _count_evidence(self, sightings: list[Sighting], live: list[dict[int, Float32[ndarray, "4"]]], plan: IdentityPlan) -> None:
        """Add one detection pass to :attr:`evidence`."""
        for later, first in plan.joined.items():
            old, kept = self.evidence.pop(later, Evidence()), self.evidence.setdefault(first, Evidence())
            kept.chances, kept.hits, kept.score_sum = kept.chances + old.chances, kept.hits + old.hits, kept.score_sum + old.score_sum
            kept.cameras |= old.cameras
        seen: set[tuple[int, int]] = {(camera, plan.joined.get(i, i)) for camera, boxes in enumerate(live) for i in boxes}
        for row, person_id in plan.assigned.items():
            entry: Evidence = self.evidence.setdefault(person_id, Evidence())
            entry.hits += 1
            entry.score_sum += sightings[row].score
            entry.cameras.add(sightings[row].camera)
            seen.add((sightings[row].camera, person_id))
        for _, person_id in seen:
            self.evidence.setdefault(person_id, Evidence()).chances += 1

    def _overlaps(
        self,
        camera: int,
        live: dict[int, Float32[ndarray, "4"]],
        boxes: Float32[ndarray, "n 4"],
        masks: Bool[Tensor, "n s s"] | None,
    ) -> list[dict[int, Overlap]]:
        """Overlap of every detection with every live mask of one camera: by mask if the detector gives masks, else by box."""
        ids: list[int] = list(live)
        if masks is None or not ids or not len(boxes):
            return [{i: box_overlap(live[i], box) for i in ids} for box in boxes]
        assert self.engine.tracks is not None
        step: int = self.config.engine_px // OVERLAP_PX
        held: Float32[Tensor, "p q"] = torch.stack([self.engine.tracks[camera][i].mask for i in ids])[:, ::step, ::step].flatten(1).float()
        found: Float32[Tensor, "n q"] = masks[:, ::step, ::step].flatten(1).float()
        inside: Float32[Tensor, "n p"] = found @ held.T
        area: Float32[Tensor, "p"] = held.sum(dim=1)
        union: Float32[Tensor, "n p"] = found.sum(dim=1, keepdim=True) + area - inside
        table: Float32[ndarray, "2 n p"] = torch.stack([inside / union.clamp(min=1.0), inside / area.clamp(min=1.0)]).cpu().numpy()
        return [{i: Overlap(float(table[0, n, p]), float(table[1, n, p])) for p, i in enumerate(ids)} for n in range(len(boxes))]

    def _twins(self, live: list[dict[int, Float32[ndarray, "4"]]]) -> list[list[tuple[int, int]]]:
        """Per camera, the pairs of ids whose masks cover the same body."""
        twins: list[list[tuple[int, int]]] = []
        step: int = self.config.engine_px // OVERLAP_PX
        for camera, boxes in enumerate(live):
            pairs: list[tuple[int, int]] = [(a, b) for a, b in combinations(boxes, 2) if box_overlap(boxes[a], boxes[b]).iou >= TWIN_IOU / 2]
            if not pairs:
                twins.append([])
                continue
            assert self.engine.tracks is not None
            masks: dict[int, Bool[Tensor, "q q"]] = {i: self.engine.tracks[camera][i].mask[::step, ::step] for pair in pairs for i in pair}
            iou: Float32[Tensor, "k"] = torch.stack([(masks[a] & masks[b]).sum() / (masks[a] | masks[b]).sum().clamp(min=1) for a, b in pairs])
            twins.append([pair for pair, value in zip(pairs, iou.tolist(), strict=True) if value >= TWIN_IOU])
        return twins

    # ── Output ─────────────────────────────────────────────────────────────

    def _compose(self, frames: Sequence[UInt8[Tensor, "3 _h _w"]], cameras: Sequence[RigCamera | None]) -> FramePeople:
        """Id images at the frames' own sizes: the strongest mask logit wins a pixel that two people claim."""
        assert self.engine.tracks is not None
        images: list[UInt8[Tensor, "_h _w"]] = []
        for frame, results in zip(frames, self.engine.results, strict=True):
            size: tuple[int, int] = (frame.shape[1], frame.shape[2])
            if not results:
                images.append(torch.zeros(size, dtype=torch.uint8, device=frame.device))
                continue
            logits: Float32[Tensor, "p 1 s s"] = torch.cat([result.masks_logits[:, :1] for result in results.values()]).float()
            best = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)[:, 0].max(dim=0)
            values: UInt8[Tensor, "p"] = torch.tensor([i + 1 for i in results], dtype=torch.uint8, device=frame.device)
            images.append(torch.where(best.values > 0.0, values[best.indices], torch.zeros_like(values[:1])))
        boxes: list[dict[int, Float32[ndarray, "4"]]] = self._live_boxes(frames)
        views: list[dict[int, PersonView]] = [
            {i: PersonView(box_xyxy=box, score=self.engine.tracks[c][i].score) for i, box in camera_boxes.items()} for c, camera_boxes in enumerate(boxes)
        ]
        fans: dict[int, list[RayFan]] = {}
        for c, camera_boxes in enumerate(boxes):
            for i, box in camera_boxes.items():
                fan: RayFan | None = self._fan(box, frames[c], cameras[c])
                if fan is not None:
                    fans.setdefault(i, []).append(fan)
        positions: dict[int, Float64[ndarray, "3"]] = {
            i: point for i, person_fans in fans.items() if (point := meeting_point(person_fans)) is not None
        }
        return FramePeople(frame=self._frames_seen, id_images=images, views=views, positions=positions)


def _to_square(frame: UInt8[Tensor, "3 h w"], side: int) -> UInt8[Tensor, "3 s s"]:
    """A frame stretched to the engine's square, area-filtered."""
    small: Float32[Tensor, "1 3 s s"] = F.interpolate(frame[None].float(), size=(side, side), mode="bilinear", align_corners=False, antialias=True)
    return small[0].round().clamp(0, 255).to(torch.uint8)


def _masks_to_square(masks: Bool[Tensor, "n h w"], side: int) -> Bool[Tensor, "n s s"]:
    """Detector masks on the engine's square."""
    if not masks.shape[0]:
        return torch.zeros((0, side, side), dtype=torch.bool, device=masks.device)
    return F.interpolate(masks[:, None].float(), size=(side, side), mode="area")[:, 0] >= 0.5
