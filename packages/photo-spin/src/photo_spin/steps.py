"""The four parts of a run, each with a switch: what needs what, and what a run will do."""

from dataclasses import dataclass
from typing import Literal, TypeAlias

StepName: TypeAlias = Literal["cut_out", "video", "masks", "scene"]
LABELS: dict[StepName, str] = {"cut_out": "cut-out", "video": "video", "masks": "masks", "scene": "3D"}
NEEDS: dict[StepName, StepName] = {"masks": "video", "scene": "masks"}
"""3D needs the masks: the background of the video stands still while the person turns, so it would hide the turn."""
REASONS: dict[StepName, str] = {"masks": "the masks need a video", "scene": "3D needs the masks"}
SECONDS: dict[StepName, int] = {"cut_out": 2, "video": 70, "masks": 10, "scene": 30}
"""Measured on an RTX 5090, with the models loaded."""
LOAD_VIDEO_MODEL_SECONDS: int = 40
BODY_SECONDS: int = 75
"""What following a 3D body adds to the first video of a photo."""


@dataclass(frozen=True, slots=True)
class Steps:
    """The switches, in the order in which the parts run."""

    cut_out: bool = True
    """Cut the person out of the photo; without it the video model sees the photo as it is."""
    video: bool = True
    """Draw the turntable video."""
    masks: bool = True
    """Cut the person out of every frame of the video. Needs a video."""
    scene: bool = True
    """Cameras, depth and points from the masked frames. Needs the masks."""

    def on(self) -> list[StepName]:
        """The names of the steps that are switched on, in order."""
        return [name for name in LABELS if getattr(self, name)]


def resolve(steps: Steps, done: frozenset[StepName], switched_off: bool = False) -> tuple[Steps, str]:
    """Make the switches fit together.

    Args:
        steps: The switches as the user left them.
        done: The steps that are ready from before for this photo, seed and settings.
        switched_off: The user has just switched something off: what needs it goes off too, instead of bringing it back.

    Returns:
        The switches to use, and one line on what changed and why, or an empty string.
    """
    on: set[StepName] = set(steps.on())
    changes: list[str] = []
    for name, need in list(NEEDS.items()) if switched_off else reversed(NEEDS.items()):
        if name in on and need not in on and need not in done:
            on ^= {name} if switched_off else {need}
            changes.append(REASONS[name])
    if not changes:
        return steps, ""
    note: str = f"{' and '.join(changes)}: switched {'off' if switched_off else 'on'} too."
    return Steps(**{name: name in on for name in LABELS}), note[0].upper() + note[1:]


def plan_line(steps: Steps, done: frozenset[StepName], video_model_loaded: bool, new_body: bool = False) -> str:
    """What Spin will do with these switches, and about how long it takes. ``new_body``: the video must first find a 3D body to follow."""
    if not steps.on():
        return "Switch on at least one part."
    todo: list[StepName] = [name for name in steps.on() if name not in done]
    ready: list[str] = [LABELS[name] for name in steps.on() if name in done]
    line: str = "Spin will run: " + ", ".join(f"{LABELS[name]} {SECONDS[name] + (BODY_SECONDS if new_body and name == 'video' else 0)} s" for name in todo) + "." if todo else "Nothing to run."
    if "video" in todo and not video_model_loaded:
        line += f" The first video also loads its model, {LOAD_VIDEO_MODEL_SECONDS} s."
    return line + (f" Ready from before: {', '.join(ready)}." if ready else "")
