"""What a run shows in Rerun: the source at once, the result part by part."""

import rerun as rr
import rerun.blueprint as rrb
import torch
from jaxtyping import UInt8
from torch import Tensor

TIMELINE: str = "video_time"
LONGEST_SIDE: int = 1280
"""Larger frames are made smaller for the viewer; the file keeps them."""


def blueprint() -> rrb.Blueprint:
    """The source beside the result."""
    views: list[rrb.View] = [rrb.Spatial2DView(origin="source", name="Source"), rrb.Spatial2DView(origin="result", name="Result")]
    return rrb.Blueprint(
        rrb.Horizontal(*views, column_shares=[1, 2]), rrb.TimePanel(state="collapsed", timeline=TIMELINE, loop_mode="all"), collapse_panels=True
    )


def log_frames(entity: str, frames: UInt8[Tensor, "n 3 h w"], start: int, fps: float) -> None:
    """Show frames of a video.

    Args:
        entity: ``source`` or ``result``.
        frames: In RAM.
        start: The number of the first one.
        fps: Frames per second.
    """
    scale: float = min(1.0, LONGEST_SIDE / max(frames.shape[2:]))
    for index, frame in enumerate(frames):
        picture: Tensor = frame
        if scale < 1:
            size: tuple[int, int] = (round(frame.shape[1] * scale), round(frame.shape[2] * scale))
            picture = torch.nn.functional.interpolate(frame[None].float(), size, mode="area")[0].round().byte()
        rr.set_time(TIMELINE, duration=(start + index) / fps)
        rr.log(entity, rr.Image(picture.permute(1, 2, 0).contiguous().numpy()).compress(jpeg_quality=85))
    rr.reset_time()
