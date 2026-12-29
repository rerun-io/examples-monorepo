from dataclasses import dataclass
from pathlib import Path

import torch

from simtwin import person_sim as sim
from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import MAIN_EPISODE, episode_work_dir
from simtwin.person_eval import MAIN_HELD_OUT_FRAMES
from simtwin.person_parts_io import PersonPartsManifest, load_aligned_body_mid
from simtwin.person_textures import read_tracks
from simtwin.types import load_json_record, save_json_record


@dataclass
class Config:
    episode: str = MAIN_EPISODE
    manifest: Path | None = None
    step1: Path | None = None
    out: Path = Path("run_out/person_r2/p6_smoke")
    held_out: tuple[int, ...] = MAIN_HELD_OUT_FRAMES


def main(config: Config) -> None:
    torch.set_num_threads(2)
    manifest = load_json_record(PersonPartsManifest, config.manifest) if config.manifest else None
    episode = manifest.episode_id if manifest else config.episode
    out = config.out / "mjcf_person_r2"
    out.mkdir(parents=True, exist_ok=True)
    joints = load_aligned_body_mid((config.step1 or episode_work_dir(episode) / "person_r2/step1") / "aligned_body_mid.rrd").joints
    result = sim.cloth(out, joints)
    frames = []
    counts = {}
    if manifest:
        if len(joints) != manifest.num_frames:
            raise ValueError("Body and part frame counts differ")
        tracks = read_tracks(manifest)
        sim.export_groups(out, manifest, tracks)
        sim.recording(config.out, load_form_hoi_episode(episode), tracks, manifest)
        frames = sorted(set(range(0, len(joints), 10)) | {t for t in config.held_out if 0 <= t < len(joints)})
        counts = sim.audit(tracks, frames)
    save_json_record(sim.PersonR2SimReport(result, frames, counts), config.out / "sim_report.json")
