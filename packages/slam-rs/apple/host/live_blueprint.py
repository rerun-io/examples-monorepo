"""CLI shim to write the unified ``slam_viewer_{portrait,landscape}.rbl`` blueprints from ``slam_rs.blueprint``.

Run:
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/live_blueprint.py --out packages/slam-rs/apple/blueprints
"""

from dataclasses import dataclass
from pathlib import Path

import tyro

from slam_rs.blueprint import APPLICATION_ID, slam_viewer_blueprint


@dataclass(frozen=True, slots=True)
class Config:
    out: Path
    """Directory the unified portrait and landscape .rbl files are written to."""


def main(config: Config) -> None:
    config.out.mkdir(parents=True, exist_ok=True)
    for stale in config.out.glob("slam_viewer_*.rbl"):
        stale.unlink()
    for orient, portrait in (("portrait", True), ("landscape", False)):
        path: Path = config.out / f"slam_viewer_{orient}.rbl"
        slam_viewer_blueprint(portrait=portrait).save(APPLICATION_ID, str(path))
        print(path, path.stat().st_size, "bytes")


if __name__ == "__main__":
    main(tyro.cli(Config))
