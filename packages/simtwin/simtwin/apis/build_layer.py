from dataclasses import dataclass
from pathlib import Path

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.blueprint import layout
from simtwin.paths import MAIN_EPISODE, episode_small_layer
from simtwin.rerun_layer import merge, write_layer
from simtwin.viewer_capture import capture, clip


@dataclass
class Config:
    out: Path
    episode_id: str = MAIN_EPISODE
    manifest: Path | None = None
    inventory: Path | None = None
    person_track: Path | None = None
    replay_rrd: Path | None = None
    physics_report: Path | None = None
    clip_frames: int = 0
    screenshots: bool = False


def main(config: Config) -> None:
    config.out.mkdir(parents=True, exist_ok=True)
    episode = load_form_hoi_episode(config.episode_id)
    layout(object_id=episode.object_id).save("dataforge", config.out / "blueprint.rbl")
    write_layer(
        episode,
        config.out,
        config.manifest,
        inventory=config.inventory,
        person_track=config.person_track,
        replay_rrd=config.replay_rrd,
        physics_report=config.physics_report,
    )
    merge(episode_small_layer(config.episode_id, "base"), config.out)
    if config.clip_frames:
        clip(config.out, config.clip_frames)
    if config.screenshots:
        capture(config.out, bool(config.clip_frames))
