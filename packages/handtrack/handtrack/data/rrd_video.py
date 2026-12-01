"""One camera's video from a segment's base ``.rrd`` behind the ``ChunkedVideoDecoder`` calls ``pipeline.decoded_frames`` makes.

The sample times are the ``frame_index`` values (``index.t_ns``), so a timeline whose ``video_time_ns`` holds frame indices matches
them exactly. Frames come back as BT.709 luma in channel 0 (``data.luma``): the catalog streams the tracker reads elsewhere are grey.
"""

import numpy as np
import torch
from jaxtyping import UInt8
from simplecv.catalog_video_codec import wrap_mp4
from simplecv.catalog_video_reader import MP4_FPS, StreamIndex
from torch import Tensor

from handtrack.data.luma import grey_from_rgb
from handtrack.data.rrd_frames import CameraVideo

DECODE_SLICE: int = 4
"""Frames per NVDEC call: 4 x 1080p is 25 MB of RGB and 100 MB of float luma."""


class RrdVideo:
    """Samples from the first keyframe on, decoded by one whole-clip ``VideoDecoder`` (NVDEC on ``cuda``)."""

    def __init__(self, entity: str, video: CameraVideo, device: torch.device) -> None:
        from torchcodec.decoders import VideoDecoder

        if not video.keyframes.any():
            raise ValueError(f"{entity}: no keyframe in the recording")
        lead: int = int(np.flatnonzero(video.keyframes)[0])
        self.index: StreamIndex = StreamIndex(entity, video.frames[lead:].copy(), video.keyframes[lead:].copy(), video.codec)
        if device.type == "cuda":
            from simplecv.video_io import bind_cuda_device

            bind_cuda_device(str(device))
        self._decoder = VideoDecoder(wrap_mp4(video.samples[lead:], video.keyframes[lead:].tolist(), MP4_FPS, codec=video.codec), device=str(device),
                                     seek_mode="exact", num_ffmpeg_threads=0)

    def __len__(self) -> int:
        return len(self.index.times)

    def get_frames_at(self, indices: list[int]) -> UInt8[Tensor, "n 1 h w"]:
        """``DECODE_SLICE`` frames at a time, so the decoded RGB and its float luma stay small (the GPU is shared)."""
        return torch.cat([grey_from_rgb(self._decoder.get_frames_at(indices[s : s + DECODE_SLICE]).data) for s in range(0, len(indices), DECODE_SLICE)])[:, None]
