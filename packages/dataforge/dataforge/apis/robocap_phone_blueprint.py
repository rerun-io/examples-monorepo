"""Write the RoboCap phone layout (``build_phone_blueprint``) as an ``.rbl`` for the live app's web viewer."""

from dataclasses import dataclass
from pathlib import Path

from dataforge.datasets.robocap import build_phone_blueprint
from dataforge.robocap_kalibr import CAMERA_DISPLAY_ORDER

APPLICATION_ID: str = "robocap"
"""The live recorder's application id: a blueprint applies only to recordings of the same application."""


@dataclass
class Config:
    """Write the phone blueprint; needs no corpus or calibration."""

    output: Path
    """Destination ``.rbl`` path (overwritten)."""


def main(config: Config) -> None:
    """Save the phone layout under the live recorder's application id."""
    config.output.parent.mkdir(parents=True, exist_ok=True)
    build_phone_blueprint(list(CAMERA_DISPLAY_ORDER)).save(APPLICATION_ID, str(config.output))
