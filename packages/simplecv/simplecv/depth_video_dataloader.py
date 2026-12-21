"""The Rerun dataloader's ``DepthVideoStream`` decoder: random access to frame t returns its exact 10-bit depth codes.

Import this module explicitly: it needs ``rerun-sdk``'s ``dataloader`` extra (torch, torchvision), which only the catalog
lanes install, so it is never re-exported from ``simplecv/__init__.py``. :mod:`simplecv.depth_video` reads the same
streams without it.

``DepthVideoDecoder`` is the dataloader's ``VideoFrameDecoder`` with the frame conversion swapped: GOP batching, codec
session reuse and the keyframe check stay upstream's. Like ``VideoFrameDecoder`` it declares the sibling
``<entity>:DepthVideoStream:is_keyframe``, so the dataloader can fetch each sample's window from its prior keyframe;
a stream logged without those markers is refused when the dataset is built (``Field 'depth' cannot resolve a column in
the dataset schema: '<entity>:DepthVideoStream:is_keyframe'``).
"""

from typing import TYPE_CHECKING

import numpy as np
import torch
from av import VideoFrame
from jaxtyping import Float32, UInt16
from numpy import ndarray
from rerun.experimental.dataloader import VideoFrameDecoder
from torch import Tensor

from simplecv.depth_video import depth_meters, luma_codes

if TYPE_CHECKING:
    from torchcodec.decoders import RawFrame


class DepthVideoDecoder(VideoFrameDecoder):
    """Decode ``Field("<entity>:DepthVideoStream:sample", decode=DepthVideoDecoder(...))`` to ``[1, H, W]`` depth.

    Without ``meter`` each frame is its ``uint16`` codes (the ``[1, H, W]`` layout ``ImageDecoder`` gives a 16-bit depth
    PNG); with it, ``float32`` metres, ``code / meter``. Code 0 (no depth) stays 0 either way. A frame whose window does
    not start at a keyframe comes back ``None``, as with ``VideoFrameDecoder``.
    """

    def __init__(self, *, meter: float | None = None, max_decoder_sessions: int = 8) -> None:
        """Args:
        meter: Codes per metre, the stream's static ``DepthVideoStream:meter``; ``None`` returns the codes.
        max_decoder_sessions: Live codec contexts kept for windows that extend an earlier one.

        Raises:
            ValueError: ``meter`` is not positive.
        """
        if meter is not None and not meter > 0:
            raise ValueError(f"meter must be positive, got {meter}")
        # The override below replaces a private method of an experimental API: if a Rerun bump renames it, this decoder
        # would silently return upstream's 8-bit RGB instead of depth codes.
        if not callable(getattr(VideoFrameDecoder, "_frame_to_tensor", None)):
            raise RuntimeError("rerun's VideoFrameDecoder no longer has _frame_to_tensor, which DepthVideoDecoder overrides; port the override")
        super().__init__(codec="av1", max_decoder_sessions=max_decoder_sessions)
        self.meter: float | None = meter

    def __repr__(self) -> str:
        return f"DepthVideoDecoder(meter={self.meter!r})"

    def _frame_to_tensor(self, frame: "VideoFrame | RawFrame") -> Tensor:
        """Depth in place of upstream's RGB: both the default capture and the view-mode frame bank call this."""
        # Since Rerun 0.46 the parent also takes torchcodec frames; this decoder keeps the default PyAV backend.
        if not isinstance(frame, VideoFrame):
            raise TypeError(f"DepthVideoDecoder decodes with PyAV; got {type(frame).__name__}")
        codes: UInt16[ndarray, "h w"] = luma_codes(frame)
        if self.meter is None:
            return torch.from_numpy(codes[None])
        metres: Float32[ndarray, "1 h w"] = depth_meters(codes[None], self.meter)
        return torch.from_numpy(np.ascontiguousarray(metres))
