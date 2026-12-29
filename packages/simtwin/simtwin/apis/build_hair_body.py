from dataclasses import dataclass
from pathlib import Path

import cv2
import torch

from simtwin import person_align as align
from simtwin import person_eval as ev
from simtwin import person_hair_body as hb
from simtwin import person_parts_io as io
from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, SECOND_EPISODE, episode_work_dir
from simtwin.types import load_json_record, save_json_record


@dataclass
class Config:
    episode: str = MAIN_EPISODE
    assets: Path = Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots"
    out: Path = Path("run_out/person_r2/parts_p3")
    step1: Path | None = None
    plates: Path | None = None
    held_out_frames: tuple[int, ...] = ()
    shoes_manifest: Path | None = None
    part_masks: Path | None = None
    composite_manifest: Path | None = None


def main(config: Config) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    ep = load_form_hoi_episode(config.episode)
    work = episode_work_dir(config.episode)
    held = config.held_out_frames or (align.EP2_HELD_OUT_FRAMES if config.episode == SECOND_EPISODE else ev.MAIN_HELD_OUT_FRAMES)
    plates = config.plates or work / "room_evidence/plates"
    step = config.step1 or work / "person_r2/step1"
    b = io.load_aligned_body_mid(step / "aligned_body_mid.rrd")
    cal = load_json_record(align.Calibration, step / "camera_photometry.json")
    if set(cal.training_ids).intersection(held):
        raise ValueError("Calibration contains holdouts")
    ids = hb.training_ids(ep.frame_count, config.part_masks, held)
    cache = ev.load_held_out_cache(ep, plates, ids)
    names, parts = hb.build(ep, b, next(config.assets.glob("*/SOMA_neutral.npz")).parent, cache, ids, cal, config.part_masks, held)
    del cache
    out = config.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    specs = hb.export(ep, out, parts)
    save_json_record(
        io.PersonPartsManifest(config.episode, ep.frame_count, str(step / "aligned_body_mid.rrd"), specs, parts["hair"][-1], ep.frame_count),
        out / "p3_manifest.json",
    )
    frames = {t: [ev.RenderPart(name, v[t], f, uv, tex) for name, (v, f, uv, tex, _) in parts.items() if tex is not None] for t in held}
    for path in (config.composite_manifest, config.shoes_manifest):
        if path is None:
            continue
        manifest = load_json_record(io.PersonPartsManifest, path)
        for spec in manifest.parts:
            if spec.part_name in ("top", "trousers", "shoes"):
                extra = io.load_part_render_frames(path.parent / spec.track_rrd_path, spec.part_name, held)
                for t in frames:
                    frames[t].append(extra[t])
    cache = ev.load_held_out_cache(ep, plates, held)
    scores = ev.evaluate_parts_sequence(
        frames,
        b.joints,
        names,
        cache,
        ev.AlexNetLPIPS(),
        held,
        bilinear=True,
        ssaa=2,
        showcase_frames=held if config.episode != MAIN_EPISODE else ev.SHOWCASE_POSES,
        save_crops_dir=out / "crops_p3",
    )
    save_json_record(align.Evaluation(*scores), out / ("p3_composite_eval.json" if config.composite_manifest else "p3_eval.json"))
