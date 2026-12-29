from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import trimesh
from PIL import Image

from simtwin import person_eval as ev
from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, SECOND_EPISODE, episode_work_dir
from simtwin.person_align import EP2_HELD_OUT_FRAMES, Calibration
from simtwin.person_parts_io import PersonPartsManifest, load_aligned_body_mid, save_part_track_rrd
from simtwin.person_textures import solve, training_ids
from simtwin.types import load_json_record, save_json_record


@dataclass
class Config:
    episode: str = MAIN_EPISODE
    manifest: Path | None = None
    step1: Path | None = None
    plates: Path | None = None
    held_out_frames: tuple[int, ...] = ()
    masks: Path | None = None
    out: Path = Path("run_out/person_r2/p6_smoke")
    held_out: tuple[int, ...] = ()
    samples: int = 8
    skin_size: int = 4096
    delight_strength: float = 0.05


def main(config: Config) -> None:
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    manifest = load_json_record(PersonPartsManifest, config.manifest) if config.manifest else None
    episode = manifest.episode_id if manifest else config.episode
    ep = load_form_hoi_episode(episode)
    root = episode_work_dir(episode)
    step = config.step1 or root / "person_r2/step1"
    masks = config.masks or root / "person_r2/part_masks"
    if not (masks / "front.h5").is_file():
        masks = masks / episode
    if config.masks is None and not masks.exists():
        masks = episode_work_dir(MAIN_EPISODE) / "person_r2/part_masks_cpu" / episode
    cal = load_json_record(Calibration, step / "camera_photometry.json")
    held = config.held_out_frames or (EP2_HELD_OUT_FRAMES if episode == SECOND_EPISODE else ev.MAIN_HELD_OUT_FRAMES)
    excluded = (*held, *config.held_out)
    if set(cal.training_ids).intersection(excluded):
        raise ValueError("Calibration contains holdouts")
    ids = set(range(ep.frame_count))
    for c in cal.cameras:
        with h5py.File(masks / f"{c}.h5") as h:
            ids.intersection_update(h["frame_indices"][:].tolist())
    pool = training_ids(ids, held_out_frames=excluded)
    if not pool or config.samples < 1:
        raise ValueError("Need at least one shared non-holdout mask frame")
    frames = [pool[i] for i in np.linspace(0, len(pool) - 1, min(len(pool), config.samples), dtype=int)]
    plates = config.plates or root / "room_evidence/plates"
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    cache = ev.load_held_out_cache(ep, plates, tuple(frames))
    body = None
    if manifest:
        from simtwin.person_textures import read_tracks

        tracks = read_tracks(manifest)
    else:
        body = load_aligned_body_mid(step / "aligned_body_mid.rrd")
        uv = body.uv_st2.copy()
        uv[:, :, 1] = 1 - uv[:, :, 1]
        tracks = {"body_skin": (body.verts, body.faces, uv)}
    updated = []
    for name, (v, f, uv) in tracks.items():
        if name == "body_collision":
            continue
        size = {"body_skin": config.skin_size, "glasses": 256}.get(name, 2048)
        tex = solve(name, tracks, cache, frames, cal, masks, size, manifest is None, config.held_out, config.delight_strength, held_out_frames=held)
        pic = Image.fromarray(tex)
        png = out / f"{name}.png"
        pic.save(png)
        glb = out / f"{name}.glb"
        visual = trimesh.visual.TextureVisuals(uv=uv.reshape(-1, 2) * [1, -1] + [0, 1], image=pic)
        trimesh.Trimesh(v[0, f.ravel()], np.arange(f.size).reshape(-1, 3), visual=visual, process=False).export(glb)
        if manifest:
            path = out / f"{name}_track.rrd"
            save_part_track_rrd(path, ep, name, v, f, uv, tex)
            spec = next(p for p in manifest.parts if p.part_name == name)
            updated.append(
                replace(spec, mesh_glb_path=str(glb.resolve()), texture_path=str(png.resolve()), track_rrd_path=str(path.resolve()), tex_size=size)
            )
        else:
            del cache
            assert body is not None
            held = tuple(i for i in held if i < len(v))
            parts = {i: [ev.RenderPart(name, v[i], f, uv, tex)] for i in held}
            with np.load(ep.soma_params_path) as data:
                names = data["joint_names"].tolist()
            scores = ev.evaluate_parts_sequence(
                parts,
                body.joints,
                names,
                ev.load_held_out_cache(ep, plates, held),
                ev.AlexNetLPIPS(),
                held,
                showcase_frames=held,
                bilinear=True,
                ssaa=2,
                save_crops_dir=out / "crops",
            )
            print(scores[0])
            save_json_record(scores[0], out / "metrics.json")
    if manifest:
        updated.extend(p for p in manifest.parts if p.part_name == "body_collision")
        save_json_record(replace(manifest, parts=updated), out / "parts.json")
