from dataclasses import dataclass
from pathlib import Path

from simtwin.paths import DEFAULT_BLENDER_BIN, MAIN_EPISODE, episode_work_dir
from simtwin.scene_compile import compile_scene


@dataclass(frozen=True, slots=True)
class Config:
    scene: Path = Path(__file__).resolve().parents[2] / "scenes/form_hoi_office"
    out: Path = Path("run_out/b3_compile")
    evidence: Path = episode_work_dir(MAIN_EPISODE) / "room_evidence"
    blender: Path = DEFAULT_BLENDER_BIN


def main(config: Config) -> None:
    compile_scene(config.scene, config.out, config.evidence, config.blender)
