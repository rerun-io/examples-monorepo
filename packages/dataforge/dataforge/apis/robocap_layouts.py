"""Write every RoboCap layout (``build_layout``) as ``robocap-<layout>.rbl`` for clients that pick one by screen shape."""

from dataclasses import dataclass
from pathlib import Path

from dataforge.datasets.robocap import write_layouts


@dataclass
class Config:
    """Write the layouts; needs no corpus or calibration."""

    output_dir: Path
    """Destination directory (created); existing files are overwritten."""


def main(config: Config) -> None:
    """Write the layouts and name each file."""
    for path in write_layouts(config.output_dir):
        print(path)
