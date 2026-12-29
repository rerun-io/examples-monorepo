"""Batched streaming masks: SAM 2 memories for every person in every camera, one GPU pass per frame.

The part both identity policies share (:mod:`posekit.multiview_people.reference_tracker`,
:mod:`posekit.multiview_people.rig_tracker`). It knows person ids only as the keys of its prompts: box prompts start or
re-anchor a mask, every other mask is propagated. A steady frame is one ``forward_batched`` call of the sam2-streaming
predictor (every camera and person batched per module, CUDA graphs per input signature). Each camera has a
``SAM2ForgetfulObjectMemoryBank``, so memory stays bounded; one predictor (one set of weights) serves all cameras.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from jaxtyping import Bool, Float32, UInt8
from numpy import ndarray
from sam2.cuda_graphs import GraphCache
from sam2.modeling.sam2_prompt import SAM2Prompt
from sam2.modeling.sam2_result import SAM2Result
from sam2.sam2_generic_video_predictor import SAM2GenericVideoPredictorState

from posekit.models.sam2_video import SAM2_VARIANT_CONFIGS, SAM2_VARIANT_WEIGHTS
from posekit.multiview_people.tracks import CameraTracks, PersonPrompt, TrackedObject

LOST_TICKS_BEFORE_REPROMPT: int = 5
"""Consecutive empty-mask ticks before a camera is eligible for re-prompting."""
CAPTURE_TICKS_PER_PROMPT: int = 12
"""Propagated ticks after each prompt of the synthetic stream that captures the
steady tick's CUDA graphs at construction (the memory window fills in ~6)."""


@dataclass(slots=True)
class MaskEngineConfig:
    """Mask model and memory options."""

    sam2_config: str = "configs/efficienttam/efficienttam_ti_512x512.yaml"
    """Hydra config name inside the vendored sam2 package. EfficientTAM-ti@512
    is the default (21.8ms/tick for 4 cams batched vs 52.6 for hiera-small);
    the golden gate passes with it (see implementation-notes)."""
    sam2_checkpoint: Path | None = None
    """SAM2-family checkpoint path (EfficientTAM via build_sam2_generic*); ``None`` downloads the weights of ``sam2_config``."""
    hypothesis: Literal["first", "best"] = "first"
    """Which of SAM 2's three masks of a propagated person is returned: the first in the decoder's order (MAMMA's
    behaviour), or the one with the highest predicted IoU, which the memories always encode."""
    transient_hold: bool = True
    """Hold the previous mask for a tick when a non-empty mask's area collapses
    suddenly (a single-tick drop well below the rolling-median area) — bridges
    1-2 tick identity flips onto distractors (e.g. a mask jumping onto a cone)
    that the empty-mask lost path cannot catch, and arms a re-prompt."""
    transient_area_frac: float = 0.45
    """Single-tick pixel area as a fraction of the rolling-median healthy area
    below which a non-empty mask is treated as a CATASTROPHIC collapse and the
    previous mask held. Tuned to catch identity flips onto small distractors
    (a mask jumping onto a cone collapses to <0.3x area — the previous on-person
    mask beats the garbage) WITHOUT firing on moderate fast-motion
    undersegmentation (~0.57x, e.g. f252 jump apex): there the previous mask is
    spatially stale and holding it would HURT (the person moved a body-width in
    one tick), so the native undersegmented mask is kept."""
    memory_window_size: int = 7
    """Sliding window of non-conditional SAM2 memories kept per object."""
    track_stride: int = 1
    """Run the mask tracker every Nth tick; skipped ticks reuse the previous
    masks. Default 1 (Pablo, 2026-06-10): stride 4 starves EfficientTAM's
    memory during fast motion and masks transiently collapse to the head
    (displayed-mask IoU vs per-frame baseline bottoms at 0.17); stride 1 is
    pixel-identical (0.999 IoU) at ~15.0 s vs 11.76 s wall for the 12.1 s clip.
    Set 4 to prioritize the realtime gate over mask cosmetics."""
    cuda_graph: bool = True
    """Replay the steady tick's modules (image encoder, memory attention per
    memory layout, mask decoder, memory encoder) from CUDA graphs instead of
    ~1200 eager launches; outputs identical to the eager path. Graphs are
    captured at construction only (one object per camera); prompt and
    re-detect ticks, and signatures not captured then, stay eager."""
    graph_capture: Literal["startup", "lazy"] = "startup"
    """When graphs are captured. ``startup``: in the constructor for one person per camera, then frozen, for a caller with
    threads that synchronise the device (mamma's fit). ``lazy``: each module on the second use of an input layout, so
    any number of people is replayed; no other thread may synchronise the whole device meanwhile."""
    cuda_graph_max_conditional: int = 4
    """Prompted (conditional) memories each object attends to, the most recent (SAM 2 ``max_cond_frames_in_attn``;
    the bank stores only those), and graphs are captured at construction for 1..N of them: one per prompt tick
    (bootstrap + each re-prompt), so a long run keeps replaying graphs after any number of re-prompts."""
    fused_rope: bool = True
    """Rotary position encoding in one Triton kernel per q/k (memory attention
    12.3 -> 8.1 ms GPU per batched tick, identical output) instead of five
    fp32/complex passes. Process-wide switch for the vendored sam2 fork;
    ignored when Triton is missing."""
    compile_image_encoder: bool = False
    """torch.compile (inductor, static shapes) the SAM2 image encoder: fuses its
    window-partition copies, casts and norms (8.4 -> 5.1 ms GPU per B=4
    encode) at ~10 s first-build compile. Not bit-identical: inductor skips
    intermediate bf16 rounding (feature mean |diff| ~1.5% of mean |x|)."""
    device: str = "cuda"
    """Compute device."""


def resolve_checkpoint(config: MaskEngineConfig) -> Path:
    """The configured checkpoint, or the downloaded weights of the configured EfficientTAM variant.

    Raises:
        ValueError: If no checkpoint is given and the model is not a posekit variant.
    """
    from huggingface_hub import hf_hub_download

    if config.sam2_checkpoint is not None:
        return config.sam2_checkpoint
    for variant, name in SAM2_VARIANT_CONFIGS.items():
        if name == config.sam2_config:
            repo_id, repo_type, filename = SAM2_VARIANT_WEIGHTS[variant]
            return Path(hf_hub_download(repo_id=repo_id, repo_type=repo_type, filename=filename))
    raise ValueError(f"{config.sam2_config} has no default weights; pass sam2_checkpoint")


class MaskEngine:
    """Masks of all people in all cameras, propagated frame by frame."""

    def __init__(self, n_cameras: int, video_hw: tuple[int, int], config: MaskEngineConfig) -> None:
        from sam2.build_sam import build_sam2_generic_video_predictor

        self.config: MaskEngineConfig = config
        self.device: str = config.device
        self._n_cameras: int = n_cameras
        self._video_hw: tuple[int, int] = video_hw
        self.predictor = build_sam2_generic_video_predictor(config.sam2_config, str(resolve_checkpoint(config)), device=config.device)
        # Attend to the cuda_graph_max_conditional most recent prompted memories (the bank stores only those): each
        # routine re-prompt adds one, and unbounded the steady step's signature grew past the captured graphs after
        # ~4 re-prompts (~16 s single subject, ~2 s with several), every later tick eager and slower.
        self.predictor.max_cond_frames_in_attn = config.cuda_graph_max_conditional
        if config.compile_image_encoder:
            encoder = self.predictor.image_encoder
            encoder.forward = torch.compile(encoder.forward, dynamic=False)
        if config.fused_rope:
            from sam2.modeling import fused_rope

            fused_rope.ENABLED = fused_rope.triton is not None
        self.reset()
        self._graphs: GraphCache | None = None
        if config.cuda_graph and config.graph_capture == "lazy":
            self._graphs = GraphCache()
        elif config.cuda_graph:
            # Captured now, before the caller starts worker threads (mamma's fit): a capture cannot overlap one, CUDA
            # rejects that thread's torch.cuda.synchronize() while any stream captures (in every capture mode) and
            # the error invalidates the capture too. Later signatures stay eager.
            self._graphs = GraphCache()
            self._capture_steady_graphs()
            self._graphs.capture = False

    def reset(self, n_cameras: int | None = None) -> None:
        """Forget all people: the state before the first frame (weights and graphs stay), for another number of cameras if given."""
        self._n_cameras = self._n_cameras if n_cameras is None else n_cameras
        from sam2.modeling.sam2_forgetful_memory import SAM2ForgetfulObjectMemoryBank

        self._states = [
            SAM2GenericVideoPredictorState.create(
                video_hw=self._video_hw,
                memory_bank=SAM2ForgetfulObjectMemoryBank(
                    memory_temporal_stride=1,
                    memory_window_size=self.config.memory_window_size,
                    storage_device=torch.device(self.config.device),
                    max_conditional_memories=self.config.cuda_graph_max_conditional,
                ),
            )
            for _ in range(self._n_cameras)
        ]
        self.lost_ticks: list[dict[int, int]] = [{} for _ in range(self._n_cameras)]
        """Per camera, the frames in a row each person's mask has been empty or held."""
        self._area_hist: list[dict[int, list[float]]] = [{} for _ in range(self._n_cameras)]
        """Rolling window of recent healthy mask areas per camera/object (for
        transient-collapse detection); collapsed/empty ticks are not appended."""
        self._held_ticks: list[dict[int, int]] = [{} for _ in range(self._n_cameras)]
        """Consecutive ticks the previous mask has been held for an object."""
        self.tracks: list[CameraTracks] | None = None
        """The masks of the last frame; None before the first."""
        self.results: list[dict[int, SAM2Result]] = [{} for _ in range(self._n_cameras)]
        """The predictor's output of the last frame, with the mask logits behind ``tracks``."""

    def forget(self, camera: int, person_id: int) -> None:
        """Drop a person's mask memory in one camera; an unknown person is ignored."""
        from sam2.modeling.sam2_forgetful_memory import SAM2ForgetfulObjectMemoryBank

        bank = self._states[camera].memory_bank
        assert isinstance(bank, SAM2ForgetfulObjectMemoryBank)
        bank.known_obj_ids.discard(person_id)
        bank.conditional_memories.pop(person_id, None)
        bank.non_conditional_memories.pop(person_id, None)
        for kept in (self.lost_ticks, self._area_hist, self._held_ticks, self.results, self.tracks or []):
            if kept:
                kept[camera].pop(person_id, None)

    def _capture_steady_graphs(self) -> None:
        """Run a synthetic stream through ``forward_batched`` so the steady tick's graphs are captured.

        Copies of the empty memory banks see a prompt on blank frames, then
        ``CAPTURE_TICKS_PER_PROMPT`` propagated ticks, ``cuda_graph_max_conditional``
        times, at the tracker's ``track_stride``: the banks' own selection rules
        (window, pruning, pointers) decide which memory layouts a single-subject
        stream visits. A layout seen twice is captured; the ramp after each prompt,
        seen once, is left to the eager path.
        """

        h, w = self._video_hw
        states = [SAM2GenericVideoPredictorState.create(self._video_hw, copy.deepcopy(s.memory_bank)) for s in self._states]
        frames: UInt8[torch.Tensor, "c 3 h w"] = torch.zeros((len(states), 3, h, w), dtype=torch.uint8, device=self.device)
        box: torch.Tensor = torch.tensor([[0.0, 0.0, w / 2, h / 2]], device=self.device)
        frame_idx: int = 0
        for _ in range(self.config.cuda_graph_max_conditional):
            for tick in range(CAPTURE_TICKS_PER_PROMPT + 1):
                prompts = [[SAM2Prompt(obj_id=0, boxes=box)] if tick == 0 else [] for _ in states]
                self._forward_batched(states, frame_idx, frames, prompts)
                frame_idx += self.config.track_stride
        torch.cuda.synchronize()

    def _forward_batched(
        self,
        states: list[SAM2GenericVideoPredictorState],
        frame_idx: int,
        frames: UInt8[torch.Tensor, "c 3 h w"],
        prompts: list[list[SAM2Prompt]],
    ) -> list[dict[int, SAM2Result]]:
        """One ``forward_batched`` step over every camera, with every mask hypothesis or only the best (tracks read the first of them); a
        steady step is one CUDA graph replay where captured."""
        # No autocast cast cache with graphs: a graph must not read a cached cast that the region's exit frees.
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=self._graphs is None):
            return self.predictor.forward_batched(states, frame_idx, frames, prompts, [False] * len(states), graphs=self._graphs, best_only=self.config.hypothesis == "best", one_graph=self.config.graph_capture == "startup")

    def step(
        self, frame_idx: int, frames: UInt8[torch.Tensor, "c 3 h w"], prompts_per_cam: list[dict[int, PersonPrompt]]
    ) -> list[CameraTracks]:
        """Masks of every person on one synchronized frame.

        Every tick, prompted or steady, is one batched pass over all cameras and people. Prompted people decode a single
        mask (multimask off: with multimask the predicted-IoU argmax intermittently picks the whole-scene candidate);
        every person's track reads hypothesis 0.

        Args:
            frame_idx: Frame index; the memories are selected by their distance to it.
            frames: One RGB frame per camera, all of one size.
            prompts_per_cam: Per camera, the people to start or re-anchor.

        Returns:
            Per camera, one track per person it follows.
        """
        prompts: list[list[SAM2Prompt]] = [
            [
                SAM2Prompt(
                    obj_id=obj_id,
                    boxes=torch.as_tensor(prompt.box_xyxy, device=self.device).reshape(1, 4),
                    # A binary mask as saturated logits; SAM 2 resizes it to its own prompt grid.
                    masks_logits=None if prompt.mask is None else torch.where(prompt.mask, 10.0, -10.0)[None],
                )
                for obj_id, prompt in cam_prompts.items()
            ]
            for cam_prompts in prompts_per_cam
        ]
        self.results = self._forward_batched(self._states, frame_idx, frames, prompts)
        self.tracks = self._tracks_from_results(self.results)
        return self.tracks

    def _resolve_track(
        self,
        cam_idx: int,
        obj_id: int,
        mask: Bool[torch.Tensor, "h w"],
        stat_row: Float32[ndarray, "7"],
    ) -> TrackedObject:
        """Finalize one object's track: bookkeeping + transient-collapse hold.

        ``stat_row`` is ``[bbox_h_rows, x_min, y_min, x_max, y_max, pred_iou,
        area_px]`` from the GPU stats (already host-copied). Runs no CUDA sync.
        The collapse test uses the true pixel area (index 6), not the bbox row
        extent (index 0) — an undersegmented mask keeps its vertical extent
        while losing area, so only the pixel count catches it. On a sudden
        single-tick area collapse it returns the previous tick's mask/bbox and
        arms a re-prompt; otherwise it updates the rolling-area history and the
        lost-tick counter exactly as before.
        """
        nonempty: bool = float(stat_row[0]) > 0.0
        area_px: float = float(stat_row[6])
        score: float = float(stat_row[5])
        hist: list[float] = self._area_hist[cam_idx].setdefault(obj_id, [])
        median_area: float = float(np.median(hist)) if hist else 0.0
        prev: TrackedObject | None = (
            self.tracks[cam_idx].get(obj_id) if self.tracks is not None else None
        )
        collapsed: bool = (
            self.config.transient_hold
            and nonempty
            and median_area > 0.0
            and area_px < self.config.transient_area_frac * median_area
            and self._held_ticks[cam_idx].get(obj_id, 0) < LOST_TICKS_BEFORE_REPROMPT
            and prev is not None
            and prev.bbox_xyxy is not None
        )
        if collapsed:
            assert prev is not None and prev.bbox_xyxy is not None
            # Hold the previous good mask; arm the lost-track re-prompt without
            # appending the collapsed area to the healthy-area history.
            self._held_ticks[cam_idx][obj_id] = self._held_ticks[cam_idx].get(obj_id, 0) + 1
            self.lost_ticks[cam_idx][obj_id] = self.lost_ticks[cam_idx].get(obj_id, 0) + 1
            return TrackedObject(obj_id=obj_id, mask=prev.mask, bbox_xyxy=prev.bbox_xyxy, score=score)
        self._held_ticks[cam_idx][obj_id] = 0
        bbox: Float32[ndarray, "4"] | None = None
        if nonempty:
            bbox = stat_row[1:5].astype(np.float32)
            self.lost_ticks[cam_idx][obj_id] = 0
            hist.append(area_px)
            if len(hist) > 7:
                hist.pop(0)
        else:
            self.lost_ticks[cam_idx][obj_id] = self.lost_ticks[cam_idx].get(obj_id, 0) + 1
        return TrackedObject(obj_id=obj_id, mask=mask, bbox_xyxy=bbox, score=score)

    def _tracks_from_results(self, per_cam: list[dict[int, SAM2Result]]) -> list[CameraTracks]:
        """Per-camera tracks from ``forward_batched`` results: hypothesis 0 of each object, stats on the GPU, one host copy."""
        rows: list[tuple[int, int]] = [(cam_idx, obj_id) for cam_idx, results in enumerate(per_cam) for obj_id in results]
        tracks: list[CameraTracks] = [{} for _ in per_cam]
        if not rows:
            return tracks
        masks, stats = first_hypothesis_stats(
            torch.cat([per_cam[cam_idx][obj_id].masks_logits[:, :1] for cam_idx, obj_id in rows]),
            torch.cat([per_cam[cam_idx][obj_id].ious[:, :1] for cam_idx, obj_id in rows]),
        )
        all_stats: Float32[ndarray, "n 7"] = stats.cpu().numpy()
        for row, (cam_idx, obj_id) in enumerate(rows):
            tracks[cam_idx][obj_id] = self._resolve_track(cam_idx, obj_id, masks[row], all_stats[row])
        return tracks


def first_hypothesis_stats(masks_logits: torch.Tensor, ious: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Binary mask of hypothesis 0 and its per-row stats, all on GPU.

    Returns ``(masks (n, h, w) bool, stats (n, 7) float32)`` with stats rows
    ``[bbox_h_rows, x_min, y_min, x_max, y_max, pred_iou, area_px]``.
    """
    masks: torch.Tensor = masks_logits[:, 0] > 0.0
    h: int = masks.shape[1]
    w: int = masks.shape[2]
    rows: torch.Tensor = masks.any(dim=2).int()
    cols: torch.Tensor = masks.any(dim=1).int()
    stats: torch.Tensor = torch.stack(
        [
            rows.sum(dim=1),
            cols.argmax(dim=1),
            rows.argmax(dim=1),
            (w - 1) - cols.flip(1).argmax(dim=1),
            (h - 1) - rows.flip(1).argmax(dim=1),
        ],
        dim=1,
    ).float()
    area_px: torch.Tensor = masks.reshape(masks.shape[0], -1).sum(dim=1, keepdim=True).float()
    stats = torch.cat([stats, ious[:, 0:1].float(), area_px], dim=1)
    return masks, stats
