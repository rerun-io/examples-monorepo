from dataclasses import dataclass
from pathlib import Path

from simtwin.part_masks import run


@dataclass
class Config:
    out: Path = Path(__file__).resolve().parents[2] / "run_out/person_r2/part_masks_cpu"


def main(config: Config) -> None:
    run(config.out)
