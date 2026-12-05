"""A Rerun recording of a held-out comparison of two hand detectors (``eval.rtdetr_eval.ImageResult``s): the two models side by side
over the same frames.

Each image falls in one group at the operating point (score >= threshold, IoU 0.5, class-agnostic): ``candidate_wins`` (the candidate
finds more target hands than the baseline), ``candidate_loses`` (fewer), ``false_positives`` (same hands found, a detection matching no
target in either model), ``both_right`` (every target found, no false positive) or ``both_miss``. Picks cycle over episodes, so many
scenes appear, and are split evenly between the datasets.
"""
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

import cv2
import numpy as np
import torch
from jaxtyping import Bool, Float32, Int64, UInt8
from numpy import ndarray
from torch import Tensor

from handtrack.eval.rtdetr_eval import WHOLE_HAND_VISIBLE, Detections, ImageResult
from handtrack.models.egohand_rtdetr import LEFT
from handtrack.train.rtdetr_metrics import greedy_match

Group: TypeAlias = Literal["candidate_wins", "candidate_loses", "false_positives", "both_right", "both_miss"]
GROUP_TITLES: dict[Group, str] = {"candidate_wins": "fine-tune wins", "candidate_loses": "fine-tune loses", "false_positives": "false positives",
                                  "both_right": "both right", "both_miss": "both miss"}
DISPLAY_SIZE: dict[str, tuple[int, int]] = {"dataforge-gsi-robocap": (960, 540), "dataforge-gen-humanego": (800, 650)}
"""Display (width, height) per dataset: half the camera resolution, the same for every held-out episode and camera (catalog pinhole
resolutions: GSI 1920x1080, Gen-HumanEgo 1600x1300), so the 640x640 detector input is shown at its true aspect."""
COLORS_RGB: dict[str, tuple[int, int, int]] = {"truth": (40, 220, 90), "baseline": (255, 150, 30), "candidate": (60, 150, 255)}
DATASET_TAGS: dict[str, str] = {"dataforge-gsi-robocap": "GSI", "dataforge-gen-humanego": "Gen-HumanEgo"}


@dataclass(frozen=True, slots=True)
class Outcome:
    """One image at the operating point."""

    group: Group
    truth: int
    baseline_hits: int
    candidate_hits: int
    baseline_false: int
    candidate_false: int
    partial: bool
    """Any target hand with 5-16 visible keypoints."""


def operating_hits(detections: Detections, truth: Float32[Tensor, "g 4"], threshold: float) -> tuple[Bool[Tensor, " g"], int]:
    """(targets found, unmatched detections) at score >= ``threshold``, IoU 0.5."""
    confident: Bool[Tensor, " p"] = detections.scores >= threshold
    matched: Int64[Tensor, " c"] = greedy_match(detections.boxes[confident], detections.scores[confident], truth, 0.5)
    found: Bool[Tensor, " g"] = torch.zeros(truth.shape[0], dtype=torch.bool)
    found[matched[matched >= 0]] = True
    return found, int((matched < 0).sum())


def outcome(result: ImageResult, baseline: str, candidate: str, threshold: float) -> Outcome:
    """Which group ``result`` falls in when ``candidate`` is compared with ``baseline`` (module docstring)."""
    base_found, base_false = operating_hits(result.detections[baseline], result.truth_boxes, threshold)
    cand_found, cand_false = operating_hits(result.detections[candidate], result.truth_boxes, threshold)
    base_hits, cand_hits, truth = int(base_found.sum()), int(cand_found.sum()), result.truth_boxes.shape[0]
    group: Group
    if cand_hits > base_hits:
        group = "candidate_wins"
    elif cand_hits < base_hits:
        group = "candidate_loses"
    elif base_false or cand_false:
        group = "false_positives"
    elif cand_hits == truth:
        group = "both_right"
    else:
        group = "both_miss"
    return Outcome(group, truth, base_hits, cand_hits, base_false, cand_false, bool((result.visible < WHOLE_HAND_VISIBLE).any()))


def pick(indices: Sequence[int], results: Sequence[ImageResult], count: int, seed: int) -> list[int]:
    """Up to ``count`` of ``indices``, half per dataset, one per episode in a seeded episode order before any episode repeats."""
    rng: np.random.Generator = np.random.default_rng(seed)
    datasets: list[str] = sorted({results[i].dataset for i in indices})
    chosen: list[int] = []
    for d, dataset in enumerate(datasets):
        quota: int = (count - len(chosen)) // (len(datasets) - d)
        by_episode: dict[str, list[int]] = {}
        for i in indices:
            if results[i].dataset == dataset:
                by_episode.setdefault(results[i].segment, []).append(i)
        queues: list[list[int]] = [rng.permutation(by_episode[str(s)]).tolist() for s in rng.permutation(sorted(by_episode))]
        mine: list[int] = []
        while len(mine) < quota and any(queues):
            for queue in queues:
                if queue and len(mine) < quota:
                    mine.append(int(queue.pop()))
        chosen.extend(mine)
    return chosen


def side_tag(label: int) -> str:
    """"L" or "R" for an EgoHand class id."""
    return "L" if label == LEFT else "R"


def caption(result: ImageResult, found: Outcome, baseline: str, candidate: str) -> str:
    """One line naming the image, its target hands and both models' hits and false positives."""
    visible: str = ",".join(str(v) for v in result.visible.tolist()) or "none"
    return (f"{DATASET_TAGS[result.dataset]} {result.segment.split('__')[-1][:14]} f{result.frame} cam{result.camera} | visible kp {visible} | "
            f"{baseline} {found.baseline_hits}/{found.truth} (+{found.baseline_false} FP), {candidate} {found.candidate_hits}/{found.truth} "
            f"(+{found.candidate_false} FP) | {GROUP_TITLES[found.group]}")


def display_image(result: ImageResult) -> UInt8[ndarray, "h w 3"]:
    """The detector input (BGR), resized to the dataset's display size."""
    assert result.jpeg is not None, "run the eval with visuals=True to keep the images"
    image: UInt8[ndarray, "640 640 3"] = np.asarray(cv2.imdecode(np.frombuffer(result.jpeg, dtype=np.uint8), cv2.IMREAD_COLOR), dtype=np.uint8)
    return cv2.resize(image, DISPLAY_SIZE[result.dataset], interpolation=cv2.INTER_AREA)


def confident(detections: Detections, threshold: float) -> tuple[Float32[Tensor, "c 4"], list[str]]:
    """The boxes at score >= ``threshold`` and their "<side> <score>" tags."""
    keep: Bool[Tensor, " p"] = detections.scores >= threshold
    return detections.boxes[keep], [f"{side_tag(int(label))} {float(s):.2f}" for label, s in zip(detections.labels[keep], detections.scores[keep], strict=True)]


RECORDING_GROUPS: dict[Group, int] = {"candidate_wins": 90, "candidate_loses": 60, "false_positives": 60, "both_right": 50, "both_miss": 20}


def write_recording(results: Sequence[ImageResult], baseline: str, candidate: str, threshold: float, path: Path, seed: int = 0) -> Path:
    """A few hundred held-out images on the ``sample`` timeline: the image once, ground truth, both models' boxes at score >= ``threshold``,
    a caption; the blueprint shows baseline | candidate side by side, ground truth in both. Optimized with ``rerun rrd optimize``."""
    import rerun as rr
    import rerun.blueprint as rrb

    outcomes: list[Outcome] = [outcome(r, baseline, candidate, threshold) for r in results]
    chosen: list[int] = []
    for group, count in RECORDING_GROUPS.items():
        chosen += pick([i for i, o in enumerate(outcomes) if o.group == group], results, count, seed)
    taken: set[int] = set(chosen)
    partial: list[int] = [i for i, o in enumerate(outcomes) if o.partial and i not in taken]
    chosen += pick(partial, results, 40, seed)
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(name=f"{baseline} (orange) + truth (green)", origin="/", contents=["/image", "/truth", f"/{baseline}"]),
                rrb.Spatial2DView(name=f"{candidate} (blue) + truth (green)", origin="/", contents=["/image", "/truth", f"/{candidate}"]),
            ),
            rrb.TextDocumentView(name="caption", origin="/caption"),
            row_shares=[6, 1],
        ),
        collapse_panels=True,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    raw: Path = path.with_suffix(".raw.rrd")
    recording = rr.RecordingStream("egohand_rtdetr_heldout")
    recording.save(raw, default_blueprint=blueprint)
    for step, i in enumerate(chosen):
        result, found = results[i], outcomes[i]
        image: UInt8[ndarray, "h w 3"] = display_image(result)
        height, width = image.shape[:2]
        scale: Float32[Tensor, "4"] = torch.tensor([width, height, width, height], dtype=torch.float32)
        recording.set_time("sample", sequence=step)
        recording.log("image", rr.EncodedImage(contents=cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), media_type="image/jpeg"))
        recording.log("truth", rr.Boxes2D(array=(result.truth_boxes * scale).numpy(), array_format=rr.Box2DFormat.XYXY, colors=COLORS_RGB["truth"],
                                          labels=[f"{side_tag(int(label))} v{int(v)}" for label, v in zip(result.truth_labels, result.visible, strict=True)],
                                          show_labels=True))
        for role, model in (("baseline", baseline), ("candidate", candidate)):
            boxes, tags = confident(result.detections[model], threshold)
            recording.log(model, rr.Boxes2D(array=(boxes * scale).numpy(), array_format=rr.Box2DFormat.XYXY, colors=COLORS_RGB[role], labels=tags,
                                            show_labels=True))
        recording.log("caption", rr.TextDocument(caption(result, found, baseline, candidate)))
    recording.flush()
    recording.disconnect()
    rerun_bin: str = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")
    subprocess.run([rerun_bin, "rrd", "optimize", "--output", str(path), str(raw)], check=True)
    raw.unlink()
    print(f"recording: {len(chosen)} images -> {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return path


__all__ = ("Outcome", "outcome", "pick", "write_recording")
