from dataclasses import dataclass
from pathlib import Path

import cv2
import torch
from serde import serde

from simtwin import person_align
from simtwin import person_eval as ev
from simtwin import person_garments as g
from simtwin import person_parts_io as io
from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, episode_work_dir
from simtwin.types import load_json_record, save_json_record


@dataclass
class Config:
    episode: str = MAIN_EPISODE
    part_masks: Path | None = None
    step1: Path | None = None
    plates: Path | None = None
    held_out: tuple[int, ...] | None = None
    out: Path = Path("run_out/person_r2/parts_p4")
    assets: Path = Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots"


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Scores:
    top: ev.CropMetric
    trousers: ev.CropMetric
    hands: ev.CropMetric


def main(config: Config) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ep = load_form_hoi_episode(config.episode)
    root = episode_work_dir(config.episode)
    step1 = config.step1 or root / "person_r2/step1"
    held = config.held_out
    if held is None:
        if config.episode != MAIN_EPISODE:
            raise ValueError("Supply --held-out for this episode")
        held = ev.MAIN_HELD_OUT_FRAMES
    body = io.load_aligned_body_mid(step1 / "aligned_body_mid.rrd")
    model, _, _ = person_align.layer(ep, next(config.assets.glob("*/SOMA_neutral.npz")).parent, "mid")
    joint = model.public_skinning_weights().argmax(1).numpy() - 1
    names = list(model.public_joint_names)[1:]
    frames = g.fit_frames(len(body.verts), config.part_masks, held)
    plates = config.plates or root / "room_evidence/plates"
    print("loading", frames)
    cache = ev.load_held_out_cache(ep, plates, tuple(frames))
    print("fitting")
    color, labels, residual, masks = g.observations(body, cache, frames, config.part_masks, held)
    calibration = load_json_record(person_align.Calibration, step1 / "camera_photometry.json")
    regions = g.garment_regions(body, joint, color, labels, residual)
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    parts: dict[int, list[ev.RenderPart]] = {t: [] for t in held}
    specs = []
    for name, region in zip(("top", "trousers"), regions, strict=True):
        spec, track, faces, uv, tex = g.build(ep, body, cache, frames, name, region, joint, labels, residual, out, masks, calibration, held)
        specs.append(spec)
        for t in parts:
            parts[t].append(ev.RenderPart(name, track[t], faces, uv, tex))
        print(spec)
    save_json_record(
        io.PersonPartsManifest(
            config.episode, len(body.verts), "aligned_body_mid.rrd", specs, sum(s.poke_through_verts_max for s in specs), len(body.verts)
        ),
        out / "p4_manifest.json",
    )
    del cache
    if config.episode != MAIN_EPISODE:
        return
    for name in ("body_skin", "hair", "glasses", "shoes"):
        folder = root / "person_r2" / ("parts_p5" if name == "shoes" else "parts_p3")
        for t, render in io.load_part_render_frames(
            folder / f"{name}_track.rrd", name, held, folder / f"{name}_tex.png"
        ).items():
            parts[t].append(render)
    test = ev.load_held_out_cache(ep, plates, held)
    crops = ev.evaluate_parts_sequence(
        parts,
        body.joints,
        names,
        test,
        ev.AlexNetLPIPS(),
        bilinear=True,
        ssaa=2,
        save_crops_dir=out / "crops_p4",
        showcase_frames=tuple(t for t in (10, 228, 447, 753, 1016) if t in held),
    )[2]
    scores = Scores(crops["top"], crops["trousers"], crops["hands"])
    save_json_record(scores, out / "p4_eval.json")
    print(scores)
