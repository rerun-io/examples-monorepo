# Copyright (c) OpenMMLab. All rights reserved.
import importlib.util
import logging
import warnings
from collections import OrderedDict
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

import cv2
import numpy as np
import torch
from cv2 import (
    CAP_PROP_FOURCC,
    CAP_PROP_FPS,
    CAP_PROP_FRAME_COUNT,
    CAP_PROP_FRAME_HEIGHT,
    CAP_PROP_FRAME_WIDTH,
    CAP_PROP_POS_FRAMES,
)
from einops import rearrange
from jaxtyping import Float64, UInt8

from simplecv.image_types import BGRList, ImageBGR
from simplecv.nvdec_444 import Nvdec444Decoder, converts_color_space
from simplecv.ops.gpu_image import area_downscale_uint8

T = TypeVar("T")


logger: logging.Logger = logging.getLogger(__name__)

# torchcodec loads its FFmpeg libraries at import; the functions that decode import it, annotations only name the class.
if TYPE_CHECKING:
    from torchcodec.decoders import VideoDecoder
else:
    VideoDecoder = object

DecodeBackend = Literal["NVDEC", "NVDEC 4:4:4", "CPU", "CPU fallback"]
"""Which decoder produces a reader's frames: torchcodec NVDEC, PyNvVideoCodec NVDEC for 8-bit 4:4:4,
torchcodec on the CPU, or torchcodec's CPU fallback on a CUDA reader."""


def validate_video_file_path(video_path: Path) -> Path:
    """Return a valid local video file path."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    if not video_path.is_file():
        raise ValueError(f"Video path must be a file: {video_path}")
    return video_path


def required_torchcodec_int(value: int | None, name: str) -> int:
    """Return a required TorchCodec metadata integer."""
    if value is None:
        raise ValueError(f"TorchCodec metadata field {name} is missing")
    return int(value)


def required_torchcodec_float(value: float | int | None, name: str) -> float:
    """Return a required TorchCodec metadata float.

    Accepts ``int`` too: torchcodec 0.14 reports whole-number metadata (e.g.
    ``average_fps`` of 30) as ``int`` rather than ``float``; coerced below.
    """
    if value is None:
        raise ValueError(f"TorchCodec metadata field {name} is missing")
    return float(value)


def bind_cuda_device(device: str) -> None:
    """Bind the CUDA device (and its primary context) to the calling thread; no-op for CPU devices.

    torchcodec's NVDEC decoder only decodes on a thread with a current CUDA
    context. A thread that never touched CUDA fails with ``CUDA_ERROR_INVALID_CONTEXT``
    at decoder creation, or "Could not receive frame from decoder" when an existing
    decoder is advanced from it.
    """
    parsed: torch.device = torch.device(device)
    if parsed.type == "cuda":
        torch.cuda.set_device(parsed.index if parsed.index is not None else 0)


def open_decoder(video: Path, device: torch.device | str) -> VideoDecoder:
    """A decoder of ``video``'s frames as ``NHWC`` on ``device`` (NVDEC), with a warning when it decodes on the CPU.

    torchcodec falls back to the CPU by itself when NVDEC cannot decode (no ``libnvcuvid``, an unsupported video) and
    says so in ``decoder.cpu_fallback`` once a frame is decoded; the caller moves the frames to the GPU either way.
    """
    from torchcodec.decoders import VideoDecoder

    bind_cuda_device(str(device))  # NVDEC needs the CUDA context current on the calling thread, also to build the decoder
    decoder = VideoDecoder(video, dimension_order="NHWC", device=device)
    decoder.get_frame_at(0)  # the fallback status is known after a frame
    if decoder.cpu_fallback:
        logger.warning("NVDEC cannot decode %s, the CPU decodes it (slower): %s", video, decoder.cpu_fallback)
    return decoder


def rgb_chw_tensor_to_bgr_hwc(rgb_chw: UInt8[torch.Tensor, "3 h w"]) -> ImageBGR:
    """Convert an RGB ``CHW`` uint8 tensor to a BGR ``HWC`` numpy image."""
    if rgb_chw.ndim != 3 or rgb_chw.shape[0] != 3:
        raise ValueError(f"Expected RGB tensor with shape (3, *, *), got {tuple(rgb_chw.shape)}.")

    bgr_chw: UInt8[torch.Tensor, "3 h w"] = torch.flip(rgb_chw.detach(), dims=(0,))
    bgr_hwc_tensor: UInt8[torch.Tensor, "h w 3"] = rearrange(bgr_chw, "c h w -> h w c")
    bgr_hwc: ImageBGR = np.ascontiguousarray(bgr_hwc_tensor.cpu().numpy(), dtype=np.uint8)
    return bgr_hwc


def bgr_hwc_frames_to_rgb_nchw_tensor(
    bgr_frames: list[ImageBGR],
    device: str | torch.device,
) -> UInt8[torch.Tensor, "b 3 h w"]:
    """Convert BGR ``HWC`` numpy frames to a contiguous RGB ``NCHW`` tensor."""
    if not bgr_frames:
        raise ValueError("bgr_frames must contain at least one frame")

    bgr_nhwc: UInt8[np.ndarray, "b h w 3"] = np.stack(bgr_frames, axis=0)
    bgr_nhwc_cpu: UInt8[torch.Tensor, "b h w 3"] = torch.from_numpy(bgr_nhwc)
    bgr_nhwc_tensor: UInt8[torch.Tensor, "b h w 3"] = bgr_nhwc_cpu.to(device=device)
    bgr_nchw: UInt8[torch.Tensor, "b 3 h w"] = rearrange(bgr_nhwc_tensor, "b h w c -> b c h w")
    rgb_nchw: UInt8[torch.Tensor, "b 3 h w"] = torch.flip(bgr_nchw, dims=(1,)).contiguous()
    return rgb_nchw


class Cache:
    def __init__(self, capacity):
        self._cache = OrderedDict()
        self._capacity = int(capacity)
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")

    @property
    def capacity(self):
        return self._capacity

    @property
    def size(self):
        return len(self._cache)

    def put(self, key, val):
        if key in self._cache:
            return
        if len(self._cache) >= self.capacity:
            self._cache.popitem(last=False)
        self._cache[key] = val

    def get(self, key, default=None):
        val = self._cache.get(key, default)
        return val


class VideoReader:
    """Video class with similar usage to a list object.

    This video wrapper class provides convenient apis to access frames.
    There exists an issue of OpenCV's VideoCapture class that jumping to a
    certain frame may be inaccurate. It is fixed in this class by checking
    the position after jumping each time.
    Cache is used when decoding videos. So if the same frame is visited for
    the second time, there is no need to decode again if it is stored in the
    cache.

    Examples:
        >>> import mmcv
        >>> v = mmcv.VideoReader('sample.mp4')
        >>> len(v)  # get the total frame number with `len()`
        120
        >>> for img in v:  # v is iterable
        >>>     mmcv.imshow(img)
        >>> v[5]  # get the 6th frame
    """

    def __init__(self, filename: Path, cache_capacity: int = 10):
        # Check whether the video path is a url
        if not str(filename).startswith(("https://", "http://")):
            assert filename.exists(), f"file {filename} does not exist"
        self._vcap = cv2.VideoCapture(str(filename))
        assert cache_capacity > 0
        self._cache = Cache(cache_capacity)
        self._position = 0
        # get basic info
        self._width = int(self._vcap.get(CAP_PROP_FRAME_WIDTH))
        self._height = int(self._vcap.get(CAP_PROP_FRAME_HEIGHT))
        self._fps = self._vcap.get(CAP_PROP_FPS)
        self._frame_cnt = int(self._vcap.get(CAP_PROP_FRAME_COUNT))
        self._fourcc = self._vcap.get(CAP_PROP_FOURCC)

    @property
    def vcap(self):
        """:obj:`cv2.VideoCapture`: The raw VideoCapture object."""
        return self._vcap

    @property
    def opened(self):
        """bool: Indicate whether the video is opened."""
        return self._vcap.isOpened()

    @property
    def width(self):
        """int: Width of video frames."""
        return self._width

    @property
    def height(self):
        """int: Height of video frames."""
        return self._height

    @property
    def resolution(self):
        """tuple: Video resolution (width, height)."""
        return (self._width, self._height)

    @property
    def fps(self):
        """float: FPS of the video."""
        return self._fps

    @property
    def frame_cnt(self):
        """int: Total frames of the video."""
        return self._frame_cnt

    @property
    def fourcc(self):
        """str: "Four character code" of the video."""
        return self._fourcc

    @property
    def position(self):
        """int: Current cursor position, indicating frame decoded."""
        return self._position

    def _get_real_position(self):
        return int(round(self._vcap.get(CAP_PROP_POS_FRAMES)))

    def _set_real_position(self, frame_id):
        self._vcap.set(CAP_PROP_POS_FRAMES, frame_id)
        pos = self._get_real_position()
        for _ in range(frame_id - pos):
            self._vcap.read()
        self._position = frame_id

    def read(self) -> np.ndarray | None:
        """Read the next frame.

        If the next frame have been decoded before and in the cache, then
        return it directly, otherwise decode, cache and return it.

        Returns:
            ndarray or None: Return the frame if successful, otherwise None.
        """
        # pos = self._position
        if self._cache:
            img = self._cache.get(self._position)
            if img is not None:
                ret = True
            else:
                if self._position != self._get_real_position():
                    self._set_real_position(self._position)
                ret, img = self._vcap.read()
                if ret:
                    self._cache.put(self._position, img)
        else:
            ret, img = self._vcap.read()
        if ret:
            self._position += 1
        return img

    def get_frame(self, frame_id):
        """Get frame by index.

        Args:
            frame_id (int): Index of the expected frame, 0-based.

        Returns:
            ndarray or None: Return the frame if successful, otherwise None.
        """
        if frame_id < 0 or frame_id >= self._frame_cnt:
            raise IndexError(f'"frame_id" must be between 0 and {self._frame_cnt - 1}')
        if frame_id == self._position:
            return self.read()
        if self._cache:
            img = self._cache.get(frame_id)
            if img is not None:
                self._position = frame_id + 1
                return img
        self._set_real_position(frame_id)
        ret, img = self._vcap.read()
        if ret:
            if self._cache:
                self._cache.put(self._position, img)
            self._position += 1
        return img

    def current_frame(self):
        """Get the current frame (frame that is just visited).

        Returns:
            ndarray or None: If the video is fresh, return None, otherwise
            return the frame.
        """
        if self._position == 0:
            return None
        return self._cache.get(self._position - 1)

    def __len__(self):
        return self.frame_cnt

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self.get_frame(i) for i in range(*index.indices(self.frame_cnt))]
        # support negative indexing
        if index < 0:
            index += self.frame_cnt
            if index < 0:
                raise IndexError("index out of range")
        return self.get_frame(index)

    def __iter__(self):
        self._set_real_position(0)
        return self

    def __next__(self):
        img = self.read()
        if img is not None:
            return img
        else:
            raise StopIteration

    next = __next__

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback):
        self._vcap.release()


class MultiVideoReader:
    def __init__(self, video_paths: list[Path]) -> None:
        # check that all video_paths are valid
        for video_path in video_paths:
            assert video_path.exists(), f"{video_path} does not exist"

        self.video_paths: list[Path] = video_paths
        self.video_readers: list[VideoReader] = [VideoReader(video_path) for video_path in video_paths]

        # TODO: confirm that we actually want this assertion
        # assert all(
        #     reader.height == self.video_readers[0].height and reader.width == self.video_readers[0].width
        #     for reader in self.video_readers
        # )

    @property
    def height(self) -> int:
        return self.video_readers[0].height

    @property
    def width(self) -> int:
        return self.video_readers[0].width

    def __len__(self) -> int:
        # Use minimum length to ensure safe iteration
        return min(len(reader) for reader in self.video_readers)

    def __iter__(self) -> Generator[BGRList | None, None, None]:
        while True:
            bgr_list: BGRList = []
            for reader in self.video_readers:
                bgr_image: ImageBGR | None = reader.read()
                match bgr_image:
                    case _ if bgr_image is not None:
                        bgr_list.append(bgr_image)
                    case None:
                        return
            yield bgr_list

    def __getitem__(self, idx: int) -> BGRList:
        if idx < 0 or idx >= len(self):
            raise IndexError("Index out of range")
        # Collect frames from each reader
        bgr_list: BGRList = []
        for reader in self.video_readers:
            frame = reader.get_frame(idx)
            if frame is not None:
                bgr_list.append(frame)
        return bgr_list

    def get_frames_at(self, frame_indices: Sequence[int]) -> list[UInt8[torch.Tensor, "3 h w"]]:
        """Decode one RGB ``CHW`` tensor per video at per-video frame indices.

        Same contract as :meth:`TorchCodecMultiVideoReader.get_frames_at` so
        consumers stay reader-agnostic; cv2 frames are converted BGR HWC numpy
        -> RGB CHW torch on CPU.

        Args:
            frame_indices: One frame index per video, in camera order.

        Returns:
            One uint8 RGB ``CHW`` tensor per video.

        Raises:
            ValueError: If the index count mismatches the videos or a frame is missing.
        """
        if len(frame_indices) != len(self.video_readers):
            raise ValueError(f"Expected {len(self.video_readers)} frame indices, got {len(frame_indices)}.")
        frames: list[UInt8[torch.Tensor, "3 h w"]] = []
        for reader, frame_idx in zip(self.video_readers, frame_indices, strict=True):
            bgr: ImageBGR | None = reader.get_frame(int(frame_idx))
            if bgr is None:
                raise ValueError(f"Missing frame {int(frame_idx)} in video reader.")
            frames.append(rearrange(torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])), "h w c -> c h w"))
        return frames


class TorchCodecVideoReader:
    """TorchCodec reader that returns RGB uint8 tensors in ``CHW``/``NCHW`` order."""

    def __init__(
        self,
        source: Path | bytes,
        device: str | torch.device | None = None,
        num_ffmpeg_threads: int = 0,
        seek_mode: Literal["exact", "approximate"] = "approximate",
        resize_hw: tuple[int, int] | None = None,
        thread_owned: bool = False,
    ) -> None:
        """Initialize the TorchCodec tensor video reader.

        Args:
            source: Path to a video file or raw encoded video bytes.
            device: TorchCodec decode device. Defaults to CUDA when available.
            num_ffmpeg_threads: FFmpeg thread count passed to TorchCodec.
            seek_mode: TorchCodec seek mode.
            resize_hw: Optional ``(height, width)`` of yielded frames. On CUDA
                devices frames are NVDEC-decoded at native resolution and
                resized on the GPU (``F.interpolate`` area mode); on CPU the
                resize happens during decoding via TorchCodec's FFmpeg-backed
                decode-time transforms so full-resolution frames are never
                materialized. ``width``/``height``/``resolution`` report the
                post-resize dimensions; use ``source_width``/``source_height``
                for the native ones.
            thread_owned: Create the decoder and run every decode on one owned
                thread. Without it, decodes run on the calling thread, which
                gets the CUDA device bound first, so any thread may drive the
                reader; with it, decodes from several threads also serialise.

        torchcodec's NVDEC takes 4:2:0 only; an 8-bit 4:4:4 file (HEVC or H.264
        ``yuv444p``) decodes on NVDEC through PyNvVideoCodec when it is installed
        (``backend == "NVDEC 4:4:4"``). Warns (``RuntimeWarning``) when the stream
        still falls back to CPU decoding; see :attr:`backend` and :attr:`cpu_fallback`.
        """
        from torchcodec.decoders import VideoDecoder

        self._source: Path | bytes = source
        self.device: str = str(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_ffmpeg_threads: int = num_ffmpeg_threads
        self.seek_mode: Literal["exact", "approximate"] = seek_mode
        self.resize_hw: tuple[int, int] | None = resize_hw
        self._decode_thread: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="torchcodec-video-reader") if thread_owned else None
        )

        # On CPU, resize during decoding (FFmpeg scale filter). On CUDA, decode
        # native via NVDEC and resize on-GPU after decode.
        decode_time_transforms: list | None = None
        if resize_hw is not None and not self.device.startswith("cuda"):
            from torchcodec.transforms import Resize as _TorchCodecResize

            decode_time_transforms = [_TorchCodecResize(size=list(resize_hw))]

        torchcodec_decoder: VideoDecoder = self._decode(
            lambda: VideoDecoder(
                source,
                device=self.device,
                seek_mode=self.seek_mode,
                num_ffmpeg_threads=self.num_ffmpeg_threads,
                dimension_order="NCHW",
                transforms=decode_time_transforms,
            )
        )

        self._decoder: VideoDecoder | Nvdec444Decoder = torchcodec_decoder
        # torchcodec's NVDEC rejects 4:4:4 and then decodes on the CPU, uploading every frame: try
        # PyNvVideoCodec for 8-bit 4:4:4, and say so when the CPU still decodes instead of running silently slow.
        fallback_reason: str | None = (
            self._decode(lambda: str(torchcodec_decoder.cpu_fallback) if torchcodec_decoder.cpu_fallback else None)
            if self.device.startswith("cuda")
            else None
        )
        metadata = self._decode(lambda: torchcodec_decoder.metadata)
        self.backend: DecodeBackend = "NVDEC" if self.device.startswith("cuda") else "CPU"
        """Which decoder produces the frames."""
        if fallback_reason is not None:
            nvdec_444: Nvdec444Decoder | None = self._open_nvdec_444(source, metadata.pixel_format, metadata.color_space)
            if nvdec_444 is not None:
                self._decoder = nvdec_444
                self.backend = "NVDEC 4:4:4"
            else:
                self.backend = "CPU fallback"
        if self.backend == "CPU fallback":
            name: str = str(source) if isinstance(source, Path) else f"<{len(source)} bytes>"
            warnings.warn(f"NVDEC cannot decode {name}; torchcodec decodes it on the CPU ({fallback_reason})", RuntimeWarning, stacklevel=2)

        self._source_width: int = required_torchcodec_int(metadata.width, "width")
        self._source_height: int = required_torchcodec_int(metadata.height, "height")
        self._width: int = self._source_width if resize_hw is None else int(resize_hw[1])
        self._height: int = self._source_height if resize_hw is None else int(resize_hw[0])
        # CPU decode-time transforms already produce resized frames; only the
        # CUDA path needs a post-decode resize.
        self._needs_post_resize: bool = (
            resize_hw is not None
            and self.device.startswith("cuda")
            and resize_hw != (self._source_height, self._source_width)
        )
        self._fps: float = required_torchcodec_float(metadata.average_fps, "average_fps")
        self._frame_cnt: int = required_torchcodec_int(metadata.num_frames, "num_frames")
        self._position: int = 0
        self._read_chunk_size: int = 32
        self._read_buffer: UInt8[torch.Tensor, "b 3 h w"] | None = None
        self._read_buffer_start: int = 0
        self._read_buffer_stop: int = 0

    def _open_nvdec_444(self, source: Path | bytes, pixel_format: str | None, color_space: str | None) -> Nvdec444Decoder | None:
        """A PyNvVideoCodec NVDEC decoder for an 8-bit 4:4:4 file torchcodec's NVDEC rejected, or ``None``.

        ``None`` when the stream is not ``yuv444p``, signals a colour matrix the conversion does not reproduce
        (torchcodec's CPU decode does), the source is bytes, PyNvVideoCodec is not installed, or NVDEC refuses the
        stream; the CPU fallback then stays. Frames match the CPU decode within 1 LSB.
        """
        if (
            pixel_format != "yuv444p"
            or not converts_color_space(color_space)
            or not isinstance(source, Path)
            or importlib.util.find_spec("PyNvVideoCodec") is None
        ):
            return None
        try:
            return self._decode(lambda: Nvdec444Decoder(source, self.device, color_space))
        except (RuntimeError, ValueError) as error:
            warnings.warn(f"PyNvVideoCodec cannot decode {source} on NVDEC: {error}", RuntimeWarning, stacklevel=3)
            return None

    def _decode(self, callback: Callable[[], T]) -> T:
        """Run decoder work on the owned thread when one exists, else on the caller, with the CUDA device bound."""

        def bound() -> T:
            bind_cuda_device(self.device)
            return callback()

        if self._decode_thread is None:
            return bound()
        return self._decode_thread.submit(bound).result()

    def close(self) -> None:
        """Stop the owned decoder thread (and a 4:4:4 decoder's own thread). Safe to call more than once."""
        if isinstance(self._decoder, Nvdec444Decoder):
            self._decoder.close()
        if self._decode_thread is not None:
            self._decode_thread.shutdown(wait=True, cancel_futures=True)
            self._decode_thread = None

    @property
    def cpu_fallback(self) -> bool:
        """bool: ``True`` when a CUDA reader decodes on the CPU because NVDEC rejected the stream."""
        return self.backend == "CPU fallback"

    @property
    def width(self) -> int:
        """int: Width of yielded frames (post-resize when ``resize_hw`` is set)."""
        return self._width

    @property
    def height(self) -> int:
        """int: Height of yielded frames (post-resize when ``resize_hw`` is set)."""
        return self._height

    @property
    def source_width(self) -> int:
        """int: Native width of the encoded video."""
        return self._source_width

    @property
    def source_height(self) -> int:
        """int: Native height of the encoded video."""
        return self._source_height

    @property
    def resolution(self) -> tuple[int, int]:
        """tuple: Yielded resolution (width, height), post-resize when ``resize_hw`` is set."""
        return (self._width, self._height)

    @property
    def fps(self) -> float:
        """float: FPS of the video."""
        return self._fps

    @property
    def frame_cnt(self) -> int:
        """int: Total frames of the video."""
        return self._frame_cnt

    @property
    def source(self) -> Path | bytes:
        """Path | bytes: Original source (file path or bytes)."""
        return self._source

    def read(self) -> UInt8[torch.Tensor, "3 h w"] | None:
        """Read the next frame sequentially.

        Returns:
            RGB ``CHW`` uint8 tensor or ``None`` if end of video.
        """
        if self._position >= self._frame_cnt:
            return None

        if self._read_buffer is None or self._position < self._read_buffer_start or self._position >= self._read_buffer_stop:
            read_stop: int = min(self._position + self._read_chunk_size, self._frame_cnt)
            self._read_buffer = self.get_frames_in_range(self._position, read_stop)
            self._read_buffer_start = self._position
            self._read_buffer_stop = read_stop

        assert self._read_buffer is not None
        local_idx: int = self._position - self._read_buffer_start
        frame: UInt8[torch.Tensor, "3 h w"] = self._read_buffer[local_idx]
        self._position += 1
        return frame

    def get_frame(self, frame_id: int) -> UInt8[torch.Tensor, "3 h w"]:
        """Get frame by index (random access).

        Note: Random access is slower than sequential iteration due to seeking.

        Args:
            frame_id: Index of the expected frame, 0-based.

        Returns:
            RGB ``CHW`` uint8 tensor.

        Raises:
            IndexError: If frame_id is out of range.
        """
        if frame_id < 0 or frame_id >= self._frame_cnt:
            raise IndexError(f'"frame_id" must be between 0 and {self._frame_cnt - 1}')

        frame: UInt8[torch.Tensor, "3 h w"] = self._decode(lambda: self._decoder.get_frame_at(frame_id).data)
        if self._needs_post_resize:
            frame = self._maybe_resize(frame.unsqueeze(0)).squeeze(0)
        return frame

    def _maybe_resize(self, frames: UInt8[torch.Tensor, "b 3 h w"]) -> UInt8[torch.Tensor, "b 3 h w"]:
        """Resize a decoded NCHW uint8 batch on-device to ``resize_hw`` if needed.

        Processes in slices of 8 frames: the float32 intermediate of native-4K
        frames is ~100 MB each, so an unsliced 24-frame chunk peaks at ~2.4 GB
        of scratch — enough to OOM when several decoder processes share a GPU.
        """
        if not self._needs_post_resize or frames.shape[0] == 0:
            return frames
        assert self.resize_hw is not None
        resized: UInt8[torch.Tensor, "b 3 h w"] = torch.empty(
            (frames.shape[0], 3, *self.resize_hw), dtype=torch.uint8, device=frames.device
        )
        for start in range(0, frames.shape[0], 8):
            resized[start : start + 8] = area_downscale_uint8(frames[start : start + 8], self.resize_hw)
        return resized

    def get_frames_in_range(self, start: int, stop: int) -> UInt8[torch.Tensor, "b 3 h w"]:
        """Get an RGB ``NCHW`` uint8 frame range."""
        if start < 0:
            raise IndexError("start must be non-negative")
        if stop < start:
            raise ValueError("stop must be greater than or equal to start")
        clamped_stop: int = min(stop, self._frame_cnt)
        if start >= clamped_stop:
            empty: UInt8[torch.Tensor, "b 3 h w"] = torch.empty(
                (0, 3, self._height, self._width),
                dtype=torch.uint8,
                device=self.device,
            )
            return empty
        video: UInt8[torch.Tensor, "b 3 h w"] = self._decode(lambda: self._decoder.get_frames_in_range(start, clamped_stop).data)
        video = self._maybe_resize(video)
        return video

    def get_frames_in_range_with_pts(self, start: int, stop: int) -> tuple[UInt8[torch.Tensor, "b 3 h w"], Float64[np.ndarray, " b"]]:
        """:meth:`get_frames_in_range` and each frame's presentation time in the source, in seconds.

        A time-based sampler (nearest frame to a clock) needs the stream's own times, not ``index / fps``: variable
        frame rate phone video drifts from it.

        Raises:
            ValueError: If the frame range is invalid, or the stream decodes on the 4:4:4 decoder (PyNvVideoCodec), which
                reports no presentation times (open the reader on the CPU for such a stream).
        """
        if start < 0 or stop < start:
            raise ValueError(f"invalid frame range [{start}, {stop})")
        if isinstance(self._decoder, Nvdec444Decoder):
            raise ValueError(f"{self._source}: the NVDEC 4:4:4 decoder reports no presentation times")
        clamped_stop: int = min(stop, self._frame_cnt)
        if start >= clamped_stop:
            return self.get_frames_in_range(start, clamped_stop), np.zeros(0, dtype=np.float64)
        decoder = self._decoder
        batch = self._decode(lambda: decoder.get_frames_in_range(start, clamped_stop))
        return self._maybe_resize(batch.data), batch.pts_seconds.numpy().astype(np.float64)

    def iter_chunks(
        self,
        chunk_size: int = 32,
        max_frames: int | None = None,
    ) -> Generator[UInt8[torch.Tensor, "b 3 h w"], None, None]:
        """Decode the video in bounded RGB ``NCHW`` chunks."""
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        frame_count: int = len(self) if max_frames is None else min(max_frames, len(self))
        for start in range(0, frame_count, chunk_size):
            stop: int = min(start + chunk_size, frame_count)
            video: UInt8[torch.Tensor, "b 3 h w"] = self.get_frames_in_range(start, stop)
            yield video

    def __len__(self) -> int:
        return self._frame_cnt

    def __getitem__(self, index: int | slice) -> UInt8[torch.Tensor, "3 h w"] | UInt8[torch.Tensor, "b 3 h w"]:
        if isinstance(index, slice):
            indices: list[int] = list(range(*index.indices(self._frame_cnt)))
            if not indices:
                empty: UInt8[torch.Tensor, "b 3 h w"] = torch.empty(
                    (0, 3, self._height, self._width),
                    dtype=torch.uint8,
                    device=self.device,
                )
                return empty
            if index.step in (None, 1):
                return self.get_frames_in_range(indices[0], indices[-1] + 1)
            stepped_frames: UInt8[torch.Tensor, "b 3 h w"] = self._decode(lambda: self._decoder.get_frames_at(indices).data)
            return self._maybe_resize(stepped_frames)
        if index < 0:
            index += self._frame_cnt
            if index < 0:
                raise IndexError("index out of range")
        frame: UInt8[torch.Tensor, "3 h w"] = self.get_frame(index)
        return frame

    def __iter__(self):
        """Reset iterator for sequential access."""
        self._position = 0
        self._read_buffer = None
        self._read_buffer_start = 0
        self._read_buffer_stop = 0
        return self

    def __next__(self) -> UInt8[torch.Tensor, "3 h w"]:
        frame: UInt8[torch.Tensor, "3 h w"] | None = self.read()
        if frame is None:
            raise StopIteration
        return frame

    def __enter__(self):
        return self

    def __exit__(self, _exc_type, _exc_value, _traceback) -> None:
        self.close()


class TorchCodecMultiVideoReader:
    """Decode synchronized videos to RGB uint8 tensors on one device.

    The reader accepts file paths and raw encoded video bytes. Indexed access
    returns one ``CHW`` RGB tensor per video; chunked access returns one
    ``BCHW`` RGB tensor per video.
    """

    def __init__(
        self,
        video_sources: list[Path | bytes],
        device: str | torch.device | None = None,
        num_workers: int | None = None,
        num_ffmpeg_threads: int = 0,
        seek_mode: Literal["exact", "approximate"] = "approximate",
        resize_hw: tuple[int, int] | None = None,
        thread_owned: bool = False,
    ) -> None:
        """Initialize the TorchCodec multiview tensor reader.

        Args:
            video_sources: Video paths or encoded video bytes in camera order.
            device: TorchCodec decode device. Defaults to CUDA when available.
            num_workers: Number of camera decode workers. Defaults to one worker per video.
            num_ffmpeg_threads: FFmpeg thread count passed to each decoder.
            seek_mode: TorchCodec seek mode.
            resize_hw: Optional ``(height, width)`` of yielded frames; see
                :class:`TorchCodecVideoReader`. ``height``/``width`` report
                the post-resize dimensions.
            thread_owned: Give every camera reader its own decode thread; see
                :class:`TorchCodecVideoReader`.
        """
        if len(video_sources) == 0:
            raise ValueError("video_sources must contain at least one video")
        self.device: str = str(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.num_ffmpeg_threads: int = num_ffmpeg_threads
        self.num_workers: int = len(video_sources) if num_workers is None else num_workers
        if self.num_workers <= 0:
            raise ValueError("num_workers must be positive")
        self.seek_mode: Literal["exact", "approximate"] = seek_mode
        self.resize_hw: tuple[int, int] | None = resize_hw

        self._video_readers: list[TorchCodecVideoReader] = [
            TorchCodecVideoReader(
                source,
                device=self.device,
                num_ffmpeg_threads=self.num_ffmpeg_threads,
                seek_mode=self.seek_mode,
                resize_hw=self.resize_hw,
                thread_owned=thread_owned,
            )
            for source in video_sources
        ]
        self._video_paths: list[Path] = [
            source if isinstance(source, Path) else Path(f"<bytes_{idx}>")
            for idx, source in enumerate(video_sources)
        ]
        self._height: int = self._video_readers[0].height
        self._width: int = self._video_readers[0].width
        self._fps: float = self._video_readers[0].fps
        self._frame_cnt: int = min(len(reader) for reader in self._video_readers)
        self._frames_at_executor: ThreadPoolExecutor | None = None

    @property
    def video_paths(self) -> list[Path]:
        """Video file paths, with placeholders for byte-backed sources."""
        return self._video_paths

    @property
    def video_readers(self) -> list[TorchCodecVideoReader]:
        """Individual synchronized video readers."""
        return self._video_readers

    @property
    def height(self) -> int:
        return self._height

    @property
    def width(self) -> int:
        return self._width

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def frame_cnt(self) -> int:
        return self._frame_cnt

    def __len__(self) -> int:
        return self.frame_cnt

    def __iter__(self) -> Generator[list[UInt8[torch.Tensor, "3 h w"]], None, None]:
        """Iterate synchronized frames across all videos."""
        for videos in self.iter_chunks():
            chunk_frame_count: int = min(int(video.shape[0]) for video in videos)
            for local_idx in range(chunk_frame_count):
                rgb_list: list[UInt8[torch.Tensor, "3 h w"]] = [video[local_idx] for video in videos]
                yield rgb_list

    def __getitem__(self, idx: int) -> list[UInt8[torch.Tensor, "3 h w"]]:
        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError("Index out of range")
        rgb_list: list[UInt8[torch.Tensor, "3 h w"]] = self.get_frames_at([idx] * len(self._video_readers))
        return rgb_list

    def get_frames_at(self, frame_indices: Sequence[int]) -> list[UInt8[torch.Tensor, "3 h w"]]:
        """Decode one RGB ``CHW`` tensor per video at per-video frame indices.

        Unlike ``reader[idx]`` this supports per-camera indices (timestamp
        alignment across drifting streams) and decodes camera-parallel across
        the worker pool.

        Args:
            frame_indices: One frame index per video, in camera order.

        Returns:
            One uint8 RGB ``CHW`` tensor per video, on the reader's device.

        Raises:
            ValueError: If the index count mismatches the videos.
        """
        if len(frame_indices) != len(self._video_readers):
            raise ValueError(f"Expected {len(self._video_readers)} frame indices, got {len(frame_indices)}.")

        if self._frames_at_executor is None:
            # One pool for the reader's lifetime: multiview pipelines call this
            # once per synchronized timestep, so per-call pool setup/teardown
            # lands in the hot loop.
            self._frames_at_executor = ThreadPoolExecutor(max_workers=self.num_workers)
        return list(
            self._frames_at_executor.map(lambda reader, idx: reader.get_frame(idx), self._video_readers, [int(idx) for idx in frame_indices])
        )

    def close(self) -> None:
        """Shut down the persistent per-camera decode pool, if one was created, and any owned decode threads."""
        if self._frames_at_executor is not None:
            self._frames_at_executor.shutdown(wait=False)
            self._frames_at_executor = None
        for reader in self._video_readers:
            reader.close()

    def __del__(self) -> None:
        # Best-effort: don't leak decode threads when a caller never close()s.
        # getattr guards a partially-constructed reader (failed __init__).
        if getattr(self, "_frames_at_executor", None) is not None:
            self.close()

    def iter_chunks(
        self,
        chunk_size: int = 32,
        max_frames: int | None = None,
    ) -> Generator[list[UInt8[torch.Tensor, "b 3 h w"]], None, None]:
        """Decode the full multiview sequence in bounded chunks.

        Args:
            chunk_size: Number of frames per video to decode at a time.
            max_frames: Optional cap for benchmarks or smoke tests.

        Yields:
            One RGB ``BCHW`` uint8 tensor per video.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")

        frame_count: int = len(self) if max_frames is None else min(max_frames, len(self))
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            for start in range(0, frame_count, chunk_size):
                stop: int = min(start + chunk_size, frame_count)
                videos: list[UInt8[torch.Tensor, "b 3 h w"]] = list(
                    executor.map(TorchCodecVideoReader.get_frames_in_range, self._video_readers, repeat(start), repeat(stop))
                )
                yield videos
