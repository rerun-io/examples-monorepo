"""``fdanyone-soma-motion``: a SOMA-X body animation -> the SMPL-X motion file ``fdanyone-run --run.motion`` reads."""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from simplecv.video_io import TorchCodecVideoReader

from fdanyone.assets import MHR70_REGRESSOR
from fdanyone.download import create_classic_gvhmr_links
from fdanyone.video import choose_canonical_fps
from fdanyone_rerun.assets import gvhmr_root, model_dir
from fdanyone_rerun.soma_motion import Conversion, convert, rate_notes, read_main_camera, read_soma_motion, write_conversion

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
    motion = read_soma_motion(config.soma)
    camera = read_main_camera(config.camera)
    with TorchCodecVideoReader(config.video, device="cpu") as reader:
        clip_fps: Fraction = choose_canonical_fps(Fraction(reader.fps).limit_denominator(1_000_000))
        video_seconds: float = len(reader) / float(reader.fps)
    source_fps: Fraction = ASSUMED_FPS if config.source_fps is None else Fraction(config.source_fps)
    for note in rate_notes(len(motion.poses), source_fps, video_seconds, assumed=config.source_fps is None):
        print(f"[soma-motion] {note}")
    models: Path = model_dir()
    root: Path = gvhmr_root(models)
    create_classic_gvhmr_links(str(models), str(root))
    conversion: Conversion = convert(
        motion,
        camera,
        source_fps=source_fps,
        clip_fps=clip_fps,
        start_time=config.start_time,
        gvhmr_root=root,
        regressor=models / MHR70_REGRESSOR,
    )
    write_conversion(conversion, config.output)
    print(f"[soma-motion] wrote {config.output}")
    return conversion
