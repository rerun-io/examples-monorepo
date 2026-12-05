"""Visuals of a held-out comparison of two hand detectors (``eval.rtdetr_eval.ImageResult``s): a Rerun recording with the two models
side by side over the same frames, and a gallery of JPEG stills with a pyserde index for the results page.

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
from serde import serde
from serde.json import to_json
from torch import Tensor

from handtrack.eval.rtdetr_eval import WHOLE_HAND_VISIBLE, Detections, ImageResult
from handtrack.train.rtdetr_augment import LEFT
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


def draw(image: UInt8[ndarray, "h w 3"], boxes: Float32[Tensor, "n 4"], tags: list[str], color_rgb: tuple[int, int, int], thickness: int,
         place: Literal["above", "below", "inside"]) -> None:
    """Boxes (normalised xyxy) with a tag above, below or inside the top edge of each."""
    height, width = image.shape[:2]
    color_bgr: tuple[int, int, int] = (color_rgb[2], color_rgb[1], color_rgb[0])
    for box, tag in zip((boxes * torch.tensor([width, height, width, height])).round().int().tolist(), tags, strict=True):
        cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), color_bgr, thickness)
        y: int = {"above": box[1] - 6, "below": box[3] + 18, "inside": box[1] + 18}[place]
        cv2.putText(image, tag, (box[0] + 2, min(max(y, 14), height - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color_bgr, 2, cv2.LINE_AA)


def confident(detections: Detections, threshold: float) -> tuple[Float32[Tensor, "c 4"], list[str]]:
    """The boxes at score >= ``threshold`` and their "<side> <score>" tags."""
    keep: Bool[Tensor, " p"] = detections.scores >= threshold
    return detections.boxes[keep], [f"{side_tag(int(label))} {float(s):.2f}" for label, s in zip(detections.labels[keep], detections.scores[keep], strict=True)]


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class GalleryItem:
    """One gallery still in ``index.json``."""

    file: str
    group: str
    dataset: str
    segment: str
    frame: int
    camera: int
    visible: list[int]
    """Visible keypoints of each target hand."""
    truth: int
    baseline_hits: int
    candidate_hits: int
    baseline_false: int
    candidate_false: int
    caption: str


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class GalleryIndex:
    """``index.json`` of the gallery: what the page builder shows, group by group."""

    baseline: str
    candidate: str
    threshold: float
    colors: dict[str, str]
    """Role -> hex colour of its boxes: truth, baseline, candidate."""
    groups: dict[str, str]
    """Group key -> title, in page order."""
    group_sizes: dict[str, int]
    """Images per group over the whole held-out sample."""
    items: list[GalleryItem]


GALLERY_GROUPS: dict[Group, int] = {"candidate_wins": 12, "both_right": 6, "candidate_loses": 8, "false_positives": 8}
RECORDING_GROUPS: dict[Group, int] = {"candidate_wins": 90, "candidate_loses": 60, "false_positives": 60, "both_right": 50, "both_miss": 20}


def write_gallery(results: Sequence[ImageResult], baseline: str, candidate: str, threshold: float, out_dir: Path, seed: int = 0) -> GalleryIndex:
    """JPEG stills (truth green, baseline orange, candidate blue; side and score per box) and ``index.json``, in ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.jpg"):
        old.unlink()
    outcomes: list[Outcome] = [outcome(r, baseline, candidate, threshold) for r in results]
    items: list[GalleryItem] = []
    for group, count in GALLERY_GROUPS.items():
        members: list[int] = [i for i, o in enumerate(outcomes) if o.group == group]
        for rank, i in enumerate(pick(members, results, count, seed)):
            result, found = results[i], outcomes[i]
            image: UInt8[ndarray, "h w 3"] = display_image(result)
            draw(image, result.truth_boxes, [f"{side_tag(int(label))} v{int(v)}" for label, v in zip(result.truth_labels, result.visible, strict=True)],
                 COLORS_RGB["truth"], 2, place="below")
            for role, model, thickness, place in (("baseline", baseline, 3, "above"), ("candidate", candidate, 2, "inside")):
                boxes, tags = confident(result.detections[model], threshold)
                draw(image, boxes, tags, COLORS_RGB[role], thickness, place)
            text: str = caption(result, found, baseline, candidate)
            name: str = f"{group}-{rank:02d}.jpg"
            cv2.imwrite(str(out_dir / name), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
            items.append(GalleryItem(file=name, group=group, dataset=result.dataset, segment=result.segment, frame=result.frame, camera=result.camera,
                                     visible=result.visible.tolist(), truth=found.truth, baseline_hits=found.baseline_hits,
                                     candidate_hits=found.candidate_hits, baseline_false=found.baseline_false, candidate_false=found.candidate_false,
                                     caption=text))
    sizes: dict[str, int] = {group: sum(o.group == group for o in outcomes) for group in GROUP_TITLES}
    index: GalleryIndex = GalleryIndex(baseline=baseline, candidate=candidate, threshold=threshold,
                                       colors={role: "#{:02x}{:02x}{:02x}".format(*rgb) for role, rgb in COLORS_RGB.items()},
                                       groups={g: GROUP_TITLES[g] for g in GALLERY_GROUPS}, group_sizes=sizes, items=items)
    (out_dir / "index.json").write_text(to_json(index))
    print(f"gallery: {len(items)} stills in {out_dir}; group sizes {sizes}", flush=True)
    return index


def write_recording(results: Sequence[ImageResult], baseline: str, candidate: str, threshold: float, path: Path, seed: int = 0) -> Path:
    """A few hundred held-out images on the ``sample`` timeline: the image once, ground truth, both models' boxes at score >= ``threshold``,
    a caption; the blueprint shows baseline | candidate side by side, ground truth in both. Optimized with ``rerun rrd optimize``."""
    import rerun as rr
    import rerun.blueprint as rrb

    outcomes: list[Outcome] = [outcome(r, baseline, candidate, threshold) for r in results]
    chosen: list[int] = []
    for group, count in RECORDING_GROUPS.items():
        chosen += pick([i for i, o in enumerate(outcomes) if o.group == group], results, count, seed)
    partial: list[int] = [i for i, o in enumerate(outcomes) if o.partial and i not in set(chosen)]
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


__all__ = ("GalleryIndex", "GalleryItem", "Outcome", "outcome", "pick", "write_gallery", "write_recording")
