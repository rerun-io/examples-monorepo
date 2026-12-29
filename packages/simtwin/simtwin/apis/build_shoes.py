from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
import trimesh
from PIL import Image

from simtwin import person_eval as ev
from simtwin import person_parts_io as io
from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, episode_work_dir
from simtwin.person_align import Calibration, layer, training_frames
from simtwin.person_shoes import paint, shoe
from simtwin.types import load_json_record, save_json_record


@dataclass
class Config:
    episode: str = MAIN_EPISODE
    out: Path = Path("run_out/person_r2/parts_p5")
    part_masks: Path | None = None
    step1: Path | None = None
    plates: Path | None = None
    held_out: tuple[int, ...] | None = None
    assets: Path = Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots"


def save_occluded_crops(parts, body, names, cache, out, showcase):
    """Keep inspection images even when too few visible pixels remain for scoring."""
    for t in showcase:
        for cam, pose in cache.cam_poses.items():
            path = out / "crops_p5" / f"f{t:04d}_{cam}_shoes.png"
            if path.exists():
                continue
            k = cache.cam_K[cam]
            box = ev.compute_crop_boxes(body.joints[t], names, pose, k, cache.width, cache.height)["shoes"]
            x, y, r, b = box
            if r <= x or b <= y:
                continue
            rgb, cov, _ = ev.render_parts_roi(parts[t], pose, k, box, bilinear=True, ssaa=2)
            gt = cache.rgb[cam, t][y:b, x:r]
            comp = np.rint(rgb * cov[..., None] + cache.plates[cam][y:b, x:r] * (1 - cov[..., None])).clip(0, 255).astype(np.uint8)
            err = (abs(comp.astype(float) - gt).mean(2) * 4).clip(0, 255).astype(np.uint8)
            heat = cv2.applyColorMap(err, cv2.COLORMAP_INFERNO)[:, :, ::-1]
            sep = np.full((len(gt), 2, 3), 64, np.uint8)
            Image.fromarray(np.hstack([gt, sep, comp, sep, heat])).save(path)


def main(config: Config) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    ep = load_form_hoi_episode(config.episode)
    work = episode_work_dir(config.episode)
    step = config.step1 or work / "person_r2/step1"
    plates = config.plates or work / "room_evidence/plates"
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    body = io.load_aligned_body_mid(step / "aligned_body_mid.rrd")
    cal = load_json_record(Calibration, step / "camera_photometry.json")
    with np.load(next(config.assets.glob("*/SOMA_neutral.npz")), allow_pickle=True) as d:
        names = d["t_pose_world__v0.2.0__joint_names"][1:].tolist()
        feet = d["segment_feet"]
    model, _, _ = layer(ep, next(config.assets.glob("*/SOMA_neutral.npz")).parent, "mid")
    with torch.no_grad():
        rest = model.pose(torch.zeros(1, 77, 3))
    config.part_masks = config.part_masks or work / "person_r2/part_masks_cpu" / config.episode
    held = config.held_out
    if held is None:
        if config.episode != MAIN_EPISODE:
            raise ValueError("Specify --held-out for this episode")
        held = ev.MAIN_HELD_OUT_FRAMES
    ids = training_frames(range(ep.frame_count), held)
    if config.part_masks and config.part_masks.is_dir():
        common = set(ids)
        for path in config.part_masks.glob("*.h5"):
            with h5py.File(path) as h:
                common.intersection_update(h["frame_indices"][:].tolist())
        if len(common) >= 16:
            ids = sorted(common)
    frames = tuple(ids[i] for i in np.linspace(0, len(ids) - 1, 16, dtype=int))
    print("training", frames, flush=True)
    sides = ["Left", "Right"]
    which = np.linalg.norm(rest.vertices[0].numpy()[feet, None] - rest.joints[0].numpy()[[names.index(s + "Foot") for s in sides]], axis=2).argmin(1)
    cache = ev.load_held_out_cache(ep, plates, frames)
    left, right = [shoe(s, names, feet[which == i], body, frames, rest, held) for i, s in enumerate(sides)]
    parts = {t: [] for t in frames + held}
    for name in ("body_skin", "hair", "glasses", "top", "trousers") if config.episode == MAIN_EPISODE else ():
        root = work / "person_r2" / ("parts_p4" if name in ("top", "trousers") else "parts_p3")
        for t, item in io.load_part_render_frames(root / f"{name}_track.rrd", name, tuple(parts), root / f"{name}_tex.png").items():
            parts[t].append(item)
    print("painting", flush=True)
    track = np.concatenate([left[0], right[0]], 1)
    faces = np.vstack([left[1], right[1] + left[0].shape[1]])
    uv = np.vstack([left[2], right[2]])
    pokes = int((left[3] + right[3]).max())
    atlas = paint(track, faces, uv, cache, frames, config.part_masks, cal, parts, held)
    del cache
    image = Image.fromarray(atlas)
    image.save(out / "shoes_tex.png")
    st = uv.reshape(-1, 2).copy()
    st[:, 1] = 1 - st[:, 1]
    visual = trimesh.visual.texture.TextureVisuals(uv=st, image=image)
    trimesh.Trimesh(track[0, faces.ravel()], np.arange(faces.size).reshape(-1, 3), visual=visual, process=False).export(out / "shoes.glb")
    io.save_part_track_rrd(out / "shoes_track.rrd", ep, "shoes", track, faces, uv, atlas)
    spec = io.PersonPartSpec(
        "shoes",
        "shoes.glb",
        "shoes_tex.png",
        None,
        "shoes_track.rrd",
        track.shape[1],
        len(faces),
        2048,
        True,
        "shoes",
        15.0,
        1100.0,
        0.85,
        pokes,
        "Median captured sole edge",
    )
    save_json_record(io.PersonPartsManifest(config.episode, len(track), "aligned_body_mid.rrd", [spec], pokes, len(track)), out / "p5_manifest.json")
    if config.episode != MAIN_EPISODE:
        return
    parts = {t: [*parts[t], ev.RenderPart("shoes", track[t], faces, uv, atlas)] for t in held}
    cache = ev.load_held_out_cache(ep, plates, held)
    showcase = tuple(t for t in (10, 228, 447, 753, 1016) if t in held)
    result = ev.evaluate_parts_sequence(
        parts,
        body.joints,
        names,
        cache,
        ev.AlexNetLPIPS(),
        bilinear=True,
        ssaa=2,
        save_crops_dir=out / "crops_p5",
        showcase_frames=showcase,
    )
    save_occluded_crops(parts, body, names, cache, out, showcase)
    print(result[2]["shoes"])
    save_json_record(result[2]["shoes"], out / "p5_composite_eval.json")
