"""Refine a FORM-HOI take and evaluate its bare body."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import torch

from simtwin import person_align as a
from simtwin import person_eval as ev
from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, SECOND_EPISODE, episode_work_dir
from simtwin.types import save_json_record


@dataclass
class Config:
    episode_id: str = MAIN_EPISODE
    plates_dir: Path | None = None
    assets: Path = Path.home() / ".cache/huggingface/hub/models--nvidia--SOMA-X/snapshots"
    out: Path = Path("run_out/person_r2/step1")


def main(config: Config) -> None:
    torch.set_num_threads(2 if config.episode_id == SECOND_EPISODE else 3)
    cv2.setNumThreads(1)
    ep = load_form_hoi_episode(config.episode_id)
    assets = next(config.assets.glob("*/SOMA_neutral.npz")).parent
    second = config.episode_id == SECOND_EPISODE
    held_out = a.EP2_HELD_OUT_FRAMES if second else ev.MAIN_HELD_OUT_FRAMES
    showcase = a.EP2_SHOWCASE if second else ev.SHOWCASE_POSES
    ids = sorted(set(range(0, ep.frame_count, 8)) | set(held_out) | {ep.frame_count - 1})
    cache = ev.load_held_out_cache(ep, config.plates_dir or episode_work_dir(config.episode_id) / "room_evidence/plates", tuple(ids))
    low, p, t = a.layer(ep, assets, "low")
    mid, _, _ = a.layer(ep, assets, "mid")
    faces, uv, _, _, _ = a.mid_surface(mid, assets)
    outdir = config.out
    v0, j0 = a.forward(ep, mid, p, t)
    train = a.training_frames(ids, held_out)
    pp, tt = a.refine(ep, cache, train if second else ids, low, p, t)
    vv, jj = a.forward(ep, mid, pp, tt)
    if second:
        # Translate in the source coordinate system so replayed parameters match the mesh.
        lift = torch.from_numpy((1e-6 - vv[:, :, 2].min(axis=1)).clip(min=0))
        up = torch.Tensor(ep.room_frame.room_T_world[2, :3]) * torch.Tensor([1, -1, -1])
        tt += lift[:, None] * up
        vv, jj = a.forward(ep, mid, pp, tt)
    print(vv[:, :, 2].min())
    imguv = uv.copy()
    imguv[:, :, 1] = 1 - imguv[:, :, 1]
    tex, cal = a.bake(cache, vv, faces, imguv, train[::10], held_out=held_out)
    save_json_record(cal, outdir / "camera_photometry.json")
    print(cal)
    lp = ev.AlexNetLPIPS()
    scores = []
    for verts, joints in [(vv, jj), (v0, j0)]:
        parts = {f: [ev.RenderPart("body", verts[f], faces, imguv, tex)] for f in held_out}
        scores.append(
            ev.evaluate_parts_sequence(
                parts,
                joints,
                list(mid.public_joint_names)[1:],
                cache,
                lp,
                frames=held_out,
                showcase_frames=showcase,
                bilinear=True,
                ssaa=2,
                save_crops_dir=outdir / "crops_step1" if verts is vv else None,
            )
        )
        if second:
            scores[-1][3].clear()  # The standing frame IDs only describe the main take.
        print(scores[-1][0], scores[-1][-1])
    r = a.report(scores, cache, vv, jj, j0, faces, imguv, tex, held_out)
    save_json_record(r, outdir / "step1_eval.json")
    print(r.camera_shift_xy, r.acceleration_mm)
    a.record(outdir / "aligned_body_mid.rrd", ep, vv, jj, faces, uv, pp, tt)
