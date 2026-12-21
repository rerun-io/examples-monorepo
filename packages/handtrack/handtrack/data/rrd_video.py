"""One camera's video from a segment's base ``.rrd`` behind the ``ChunkedVideoDecoder`` calls ``pipeline.decoded_frames`` makes.

The sample times are the ``frame_index`` values (``index.t_ns``), so a timeline whose ``video_time_ns`` holds frame indices matches
them exactly. Frames come back as BT.709 luma in channel 0 (``simplecv.ops.gpu_image.grey_from_rgb``): the catalog streams the tracker reads elsewhere are grey.
"""

import numpy as np
import torch
from jaxtyping import Int64, UInt8
from simplecv.catalog_video_reader import StreamIndex
from simplecv.ops.gpu_image import grey_from_rgb
from torch import Tensor

from handtrack.data.rrd_frames import CameraVideo

DECODE_SLICE: int = 4
"""Frames converted to luma at a time: 4 x 1080p is 25 MB of RGB and 100 MB of float luma."""


class RrdVideo:
    """Samples from the first keyframe on, decoded through ``simplecv.packet_decode.StreamFrames`` (NVDEC on ``cuda``): one span,
    the clip held whole, so reads in sample order continue one packet window."""

    def __init__(self, entity: str, video: CameraVideo, device: torch.device) -> None:
        from simplecv.packet_decode import StreamFrames

        if not video.keyframes.any():
            raise ValueError(f"{entity}: no keyframe in the recording")
        lead: int = int(np.flatnonzero(video.keyframes)[0])
        self.index: StreamIndex = StreamIndex(entity, video.frames[lead:].copy(), video.keyframes[lead:].copy(), video.codec)
        self.device: torch.device = device
        samples: list[UInt8[np.ndarray, " b"]] = video.samples[lead:]
        self._frames: StreamFrames = StreamFrames(video.codec, device, self.index.keyframes, lambda _: 0, lambda keyframe: samples[keyframe:], entity)

    def __len__(self) -> int:
        return len(self.index.times)

    def get_frames_at(self, indices: list[int]) -> UInt8[Tensor, "n 1 h w"]:
        """In the order asked, repeats allowed. ``DECODE_SLICE`` frames are decoded and go to luma at a time, so at most that
        many RGB frames and their float luma are held at once (the GPU is shared); the window goes on across slices."""
        wanted: Int64[np.ndarray, " n"] = np.asarray(indices, dtype=np.int64)
        unique: Int64[np.ndarray, " u"] = np.unique(wanted)
        if not unique.size:
            return torch.empty((0, 1, 0, 0), dtype=torch.uint8, device=self.device)
        slices: list[UInt8[Tensor, "_ h w"]] = [
            grey_from_rgb(torch.stack(self._frames.rgb_at(unique[s : s + DECODE_SLICE].tolist()))) for s in range(0, unique.size, DECODE_SLICE)
        ]
        grey: UInt8[Tensor, "u 1 h w"] = torch.cat(slices)[:, None]
        return grey[torch.from_numpy(np.searchsorted(unique, wanted)).to(grey.device)]
