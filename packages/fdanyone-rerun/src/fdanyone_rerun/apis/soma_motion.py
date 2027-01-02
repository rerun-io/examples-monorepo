"""``fdanyone-soma-motion``: a SOMA-X body animation -> the SMPL-X motion file ``fdanyone-run --run.motion`` reads."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from fdanyone.assets import MHR70_REGRESSOR
from fdanyone.download import create_classic_gvhmr_links
from fdanyone_rerun.assets import gvhmr_root, model_dir
from fdanyone_rerun.body_motion import refuse_overwriting, save_body_motion
from fdanyone_rerun.soma_motion import (
    ClipPictures,
    Conversion,
    clip_pictures,
    convert,
    rate_notes,
    read_main_camera,
    read_soma_motion,
)

ASSUMED_FPS: Fraction = Fraction(30)
"""The rate of a SOMA file without ``--source-fps`` (as FORM-HOI)."""


@dataclass
class Config:
    """Convert a SOMA-X body animation for one run."""

    soma: Path
    """SOMA-X animation (``soma.io.save_soma_npz``); its frame 0 is the main video at 0 s."""
    camera: Path
    """The main video's camera in the animation's world, JSON: ``K`` [1 or n, 3, 3], ``cam_T_world`` [1 or n, 4, 4], optional ``up`` [3]."""
    video: Path
    """The run's main video (``--run.video``); its frame rate sets the clip's."""
    output: Path
    """The motion file to write."""
    source_fps: str | None = None
    """The animation's frame rate, ``num`` or ``num/den``. The SOMA file does not hold it: without this, 30 is assumed and said so."""
    start_time: float = 0.0
    """The run's ``--run.start-time``, seconds."""


def main(config: Config) -> Conversion:
    """Convert, print the errors, write the motion file."""
    refuse_overwriting(config.output, (config.soma, config.camera, config.video))
    motion = read_soma_motion(config.soma)
    camera = read_main_camera(config.camera)
    pictures: ClipPictures = clip_pictures(config.video, config.start_time)
    source_fps: Fraction = ASSUMED_FPS if config.source_fps is None else Fraction(config.source_fps)
    if source_fps <= 0:
        raise ValueError(f"--source-fps must be positive, got {config.source_fps}")
    for note in rate_notes(len(motion.poses), source_fps, pictures.video_seconds, assumed=config.source_fps is None):
        print(f"[soma-motion] {note}")
    models: Path = model_dir()
    root: Path = gvhmr_root(models)
    create_classic_gvhmr_links(str(models), str(root))
    conversion: Conversion = convert(
        motion,
        camera,
        source_fps=source_fps,
        clip_fps=pictures.fps,
        times=pictures.times,
        gvhmr_root=root,
        regressor=models / MHR70_REGRESSOR,
    )
    save_body_motion(conversion.file, config.output)
    print(f"[soma-motion] wrote {config.output}")
    return conversion
