"""Score the scenes of a benchmark file on their held-out cameras: one ``Report`` as JSON per scene and one table for all."""

import dataclasses
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
from jaxtyping import Float32, UInt8
from open4dgs.catalog_clip import MultiViewClip
from open4dgs.trigs_adapter import TrainedClip
from rerun.chunk import RrdReader
from serde.json import to_json
from simplecv.catalog_layers import atomic_write
from simplecv.run_record import RunRecord, read_run_record
from torch import Tensor

from studiorecon.apis.run import PeopleWay, check_folder, way_of
from studiorecon.benchmark_file import Benchmark, BenchmarkScene, read_benchmark
from studiorecon.clean_up import clean_view
from studiorecon.clip import Scene, clip_frames, read_clip, serve_clip
from studiorecon.contract import (
    BODIES_LAYER,
    GENERATED_ROOM_LAYER,
    HELD_LAYER,
    JOINTS_LAYER,
    PEOPLE_LAYER,
    REFINED_ROOM_LAYER,
    ROOM_LAYER,
    SCENE_LAYER,
    WINDOW,
    Method,
    Region,
    Report,
    Score,
    checkpoint_file,
    layer_file,
    window_layer,
)
from studiorecon.masks import MASKS_LAYER, ClipPeople, read_people_masks
from studiorecon.people import read_people_layer
from studiorecon.people_on_bodies import read_meta
from studiorecon.room import RoomConfig, make_plates, room_clip
from studiorecon.score import DrawnClip, score_scene
from studiorecon.skinned_scene import load_models

PAPER: dict[str, tuple[float, float, float]] = {"sword": (20.14, 0.648, 0.206), "karate": (19.90, 0.688, 0.160), "grappling": (19.50, 0.646, 0.204)}
"""PSNR, SSIM and LPIPS of StudioRecon's full method per scene: arXiv 2607.09125, Table 1."""
PAPER_NOTE: str = """\
"StudioRecon, as published" is Table 1 of arXiv 2607.09125: as published, not run by us; takes from the authors' scene list,
held-out cameras and first frame unknown. The paper does not say whether its scores cover the full frame, at which size, or
which LPIPS network they use. Its own 4-view baseline has 18.13 / 0.567 / 0.429, the mean of its 8 scenes (Table 4).
Our source videos are a half-size re-encoded copy."""
AUTHORS_VIDEO: dict[str, tuple[float, float, float]] = {"sword": (18.808, 0.658, 0.283), "karate": (19.558, 0.744, 0.173)}
"""PSNR, SSIM and LPIPS (AlexNet) of the held-out video that StudioRecon's authors show on their page, measured by us against the true video beside it."""
AUTHORS_VIDEO_FRAMES: int = 31
"""Every fourth of the 121 frames."""
AUTHORS_NOTE: str = """\
"Authors' camera" is the one camera per scene whose video the authors show on their page. We found it, and the part of our picture
that it shows, by matching pictures. These rows score that part only; no setting is chosen on them.
Sword's rig_11 is not in the main rows. It stands only about 16 degrees from an input camera, Sword's four held-out cameras 34 to 67.
Karate's rig_14 is one of our four, here once more by itself.
"StudioRecon, their web video" is not the row "as published": it is their compressed web video, scored by us against their own compressed true
video, every fourth frame at 1280x704, with the SSIM and LPIPS of our rows (torchmetrics). Our rows use the original pixels, every frame, at our scale.
That helps us: on the middle frame, against their compressed true video, our SSIM is 0.02 to 0.03 lower and our LPIPS 0.06 to 0.09 higher.
LPIPS: AlexNet in our rows and in "their web video". For the published table the network is unknown: the paper does not name it, and the code that
the authors publish has no scoring script; it uses LPIPS only as a training loss, with VGG."""
TUNED_ON: str = "sword"
"""The scene on whose held-out cameras the room's defaults were first tuned: its scores flatter us."""


@dataclass
class BenchmarkConfig:
    """Score what a run folder holds; the baselines need no run."""

    benchmark: Path
    """The scene file, e.g. ``benchmarks/public.toml``."""
    data: Path
    """Folder that the file's recordings are relative to."""
    run: Path
    """Run folder: ``<run>/<scene>`` holds a scene's layers and models; the scorer writes to ``<run>/score``."""
    scenes: tuple[str, ...] = ()
    """Names of the scenes to score. Default: all."""
    clean_up: bool = True
    """Score our people over the cleaned room too (``clean_up.clean_view``)."""


def clean_up_references(folder: Path, device: torch.device) -> MultiViewClip:
    """The pictures of one moment that the clean-up gets from the input cameras: the plates, as the first frame of a clip."""
    with serve_clip(folder, (MASKS_LAYER,)) as local:
        clip: MultiViewClip = read_clip(local, clip_frames(local))
        people: ClipPeople = read_people_masks(local, clip)
    return room_clip(clip, make_plates(clip, people, RoomConfig(), device))


def made_layers(folder: Path, segment: str, way: PeopleWay, held: bool) -> tuple[str, ...]:
    """The layers of a scene folder that went into its models, in the order of the stages; each says how long its stage took. Layers that are left
    from people made another way do not count."""
    people, scene = window_layer(PEOPLE_LAYER, WINDOW), window_layer(SCENE_LAYER, WINDOW)
    others: set[str] = {BODIES_LAYER} if way == "free" else {JOINTS_LAYER, scene}
    if not held:
        others.add(HELD_LAYER)
    stages: tuple[str, ...] = (MASKS_LAYER, JOINTS_LAYER, GENERATED_ROOM_LAYER, REFINED_ROOM_LAYER, ROOM_LAYER, BODIES_LAYER, HELD_LAYER, people, scene)
    return tuple(layer for layer in stages if layer not in others and layer_file(folder, layer, segment).exists())


def score_run(scene: BenchmarkScene, run: Path, seed: int, clean_up: bool) -> Report:
    """The report of one scene: the baselines, and ours when the run holds the room and the people.

    Raises:
        ValueError: If the run was made for another scene (``check_folder``): it may have seen a held-out camera.
    """
    folder, scorer = run / scene.name, run / "score" / scene.name
    segment: str = RrdReader(scene.rrd).recordings()[0].recording_id
    check_folder(folder, segment, scene, seed)
    trained: tuple[str, str] = (ROOM_LAYER, window_layer(PEOPLE_LAYER, WINDOW))
    models: tuple[DrawnClip, DrawnClip] | None = None
    clean_room: Callable[[str, Tensor, Tensor], Tensor] | None = None
    if all(path(folder, layer, segment).exists() for layer in trained for path in (layer_file, checkpoint_file)):
        device: torch.device = torch.device("cuda")
        room: TrainedClip = TrainedClip.load(checkpoint_file(folder, ROOM_LAYER, segment), device)
        models = load_models(room, checkpoint_file(folder, trained[1], segment), device)
        if clean_up:
            references: MultiViewClip = clean_up_references(folder, device)
            cleaned: dict[str, Tensor] = {}  # the authors' camera may be a held-out one

            def clean_room(name: str, K: Float32[Tensor, "3 3"], world_T_cam: Float32[Tensor, "4 4"]) -> UInt8[Tensor, "h w 3"]:
                if name not in cleaned:
                    cleaned[name] = clean_view(room, K, world_T_cam, references, scene.caption)
                return cleaned[name]

    report: Report = score_scene(scene, scene.held_out, scorer, seed=seed, models=models, clean_room=clean_room)
    if (camera := scene.authors_camera) is not None:
        # A folder of its own: one more camera would change the people's masks, and with them the main scores.
        everyone: tuple[str, ...] = tuple(dict.fromkeys((*scene.held_out, camera.name)))
        alone: Report = score_scene(
            scene, everyone, scorer / "authors_camera", seed=seed, models=models, clean_room=clean_room, only=camera.name, field_of_view=camera.field_of_view
        )
        report = dataclasses.replace(report, authors_camera=alone.scores)
    if models is None:
        return report
    layers: tuple[str, ...] = made_layers(folder, segment, *way_of(read_meta(checkpoint_file(folder, trained[1], segment))))
    with serve_clip(folder, layers) as local:
        records: dict[str, RunRecord] = {layer: read_run_record(local.dataset, segment, layer) for layer in layers}
    commits: list[str] = [records[layer].git_commit + ("-dirty" if records[layer].git_dirty_sha256 else "") for layer in trained]
    members, left_out = read_people_layer(folder, segment, WINDOW)
    return dataclasses.replace(
        report,
        commit=" and ".join(dict.fromkeys(commits)),
        people=members,
        left_out=left_out,
        seconds={layer: record.wall_s for layer, record in records.items()} | report.seconds,
    )


def table(scenes: Sequence[Scene], reports: Sequence[Report]) -> str:
    """A markdown table: per recording, region and method the mean over the held-out cameras, with the paper's numbers where it has the take; below it, how each model was made."""
    lines: list[str] = [
        "| Recording | Region | Method | PSNR | SSIM | LPIPS | Mask IoU | Warp-L2 | Angle | Cameras | Frames |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    published: bool = False
    for _, group in groupby(zip(scenes, reports, strict=True), key=lambda pair: pair[0].rrd):
        pairs: list[tuple[Scene, Report]] = list(group)
        name: str = os.path.commonprefix([scene.name for scene, _ in pairs]).rstrip("-")
        if name in PAPER:
            published = True
            psnr, ssim, lpips = PAPER[name]
            lines.append(f"| {name} | not stated | StudioRecon, as published | {psnr:.2f} | {ssim:.3f} | {lpips:.3f} | - | - | - | unknown | - |")
        lines += _rows(name, [score for _, report in pairs for score in report.scores])
        if name == TUNED_ON:
            lines.append(f"| {name} | note | the room's defaults were first tuned on these held-out cameras |{' |' * 8}")
        alone: list[Score] = [score for _, report in pairs for score in report.authors_camera]
        if alone:
            where: str = f", authors' camera {alone[0].camera}"
            if name in AUTHORS_VIDEO:
                psnr, ssim, lpips = AUTHORS_VIDEO[name]
                lines.append(
                    f"| {name} | full{where} | StudioRecon, their web video | {psnr:.2f} | {ssim:.3f} | {lpips:.3f} | - | - | {alone[0].angle_deg:.0f} deg | 1 | {AUTHORS_VIDEO_FRAMES} |"
                )
            lines += _rows(name, alone, where)
    models: list[str] = [
        f"- {report.scene}: trained at {report.commit}, seed {report.seed}; people in the model {', '.join(map(str, report.people))}; not in it: "
        f"{', '.join(f'{person} ({why})' for person, why in report.left_out.items()) or 'nobody'}; "
        + ", ".join(f"{stage} {seconds:.0f} s" for stage, seconds in report.seconds.items())
        for report in reports
        if report.commit
    ]
    notes: list[str] = [PAPER_NOTE] * published + [AUTHORS_NOTE] * any(report.authors_camera for report in reports)
    return "\n".join([*lines, *(["", *models] if models else []), *(line for note in notes for line in ("", note)), ""])


def _rows(name: str, scores: Sequence[Score], where: str = "") -> list[str]:
    """One table row per region and method: the mean over the cameras. ``where`` goes behind the region's name."""
    rows: dict[tuple[Region, Method], list[Score]] = {}
    for score in scores:
        rows.setdefault((score.region, score.method), []).append(score)
    lines: list[str] = []
    for (region, method), group in sorted(rows.items(), key=lambda row: row[0][0]):
        angles: list[str] = [f"{angle:.0f}" for angle in sorted({s.angle_deg for s in group})]
        means: list[str] = [
            f"{_mean([s.psnr for s in group]):.2f}",
            f"{_mean([s.ssim for s in group]):.3f}",
            f"{_mean([s.lpips for s in group]):.3f}",
            *("-" if math.isnan(value) else f"{value:.3f}" for value in (_mean([s.mask_iou for s in group]), _mean([s.warp_l2 for s in group]))),
            " to ".join(dict.fromkeys((angles[0], angles[-1]))) + " deg",
        ]
        lines.append(f"| {name} | {region}{where} | {method} | {' | '.join(means)} | {len(group)} | {sum(s.frames for s in group)} |")
    return lines


def _mean(values: Sequence[float | None]) -> float:
    known: list[float] = [value for value in values if value is not None]
    return sum(known) / len(known) if known else math.nan


def main(config: BenchmarkConfig) -> None:
    """Score the scenes one after another; write ``<run>/score/<scene>.json`` and ``<run>/score/<benchmark>.md``."""
    benchmark: Benchmark = read_benchmark(config.benchmark, config.data)
    unknown: set[str] = set(config.scenes) - {scene.name for scene in benchmark.scenes}
    if unknown:
        raise ValueError(f"{config.benchmark} has no scene {sorted(unknown)}")
    scenes: list[BenchmarkScene] = [scene for scene in benchmark.scenes if not config.scenes or scene.name in config.scenes]
    reports: list[Report] = []
    for scene in scenes:
        report: Report = score_run(scene, config.run, benchmark.seed, config.clean_up)
        with atomic_write(config.run / "score" / f"{scene.name}.json") as path:
            path.write_text(to_json(report))
        reports.append(report)
    text: str = table(scenes, reports)
    with atomic_write(config.run / "score" / f"{config.benchmark.stem}.md") as path:
        path.write_text(text)
    print(text)
