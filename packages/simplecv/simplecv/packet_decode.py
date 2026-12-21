"""Decode catalog video samples with torchcodec's packet API: one access unit per packet, no container.

Every catalog path decodes through here: :func:`probe_run` reads a stream run's format from its keyframes (a stream of one
segment; never shared across runs), :func:`open_stream` builds a packet decoder for it, and :class:`PacketWindow` (or
:func:`decode_window`) decodes one window of samples that opens on a keyframe. Frames convert to RGB with
:func:`simplecv.nvdec_color.rgb_from_frame`.

The torchcodec 1.0 NVDEC facts that shape it:

* A window must open on a keyframe (an inter-frame start crashes NVDEC), and every packet from that keyframe must be
  fed (NVDEC silently returns corrupt frames on a missing one). Packets whose frame is not wanted carry
  ``AV_PKT_FLAG_DISCARD``: decoded, since later frames reference them, but never copied out.
* NVDEC needs the frame size and pixel format up front or torchcodec decodes on the CPU without saying so, and it does the
  same for a pixel format NVDEC cannot decode. Either way the frames come out on CUDA, so no frame says it was decoded on
  the CPU: the probed format goes into the decoder's parameters, and :func:`open_stream` refuses formats outside
  :data:`NVDEC_PIXEL_FORMATS`. The tests prove the rest by counting host-to-device copies (``simplecv.gpu_residency``).
* A packet decoder keeps its NVDEC session across ``reset`` and breaks on another frame size, so a decoder serves one size
  and pixel format.
* NVDEC builds and advances a decoder only on a thread whose CUDA context is current: :func:`open_stream` and
  :meth:`StreamFrames.rgb_at` bind the device on the calling thread.
* H.264 on NVDEC returns a frame one packet late (AV1 and the CPU decoders return it at once): :class:`PacketWindow` feeds
  on until each wanted frame is out, so a window read piece by piece is never drained in between.
* NVDEC sizes its decode surfaces from the first SPS a packet decoder meets and keeps that session for good (``reset``
  included). A later SPS that needs more surfaces (GenRobot switches encoders mid-segment: 1 reference frame to 3) makes
  NVDEC fail pictures, whose frames never come out, with no error. Given ``reopen``, :class:`PacketWindow` drains the
  decoder at a keyframe whose SPS differs and goes on with a fresh one (:func:`sequence_header`). The old decoder must
  never see the new SPS: torchcodec then caches its undersized session under the new SPS's format, for the next decoder.

Needs torchcodec >= 1.0.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import groupby, pairwise
from typing import NamedTuple, Self, TypeAlias

import numpy as np
import torch
from jaxtyping import Bool, Int64, UInt8
from numpy import ndarray
from torch import Tensor
from torchcodec.decoders import Packet, RawFrame, VideoPacketDecoder

from simplecv.catalog_video_codec import CatalogCodecName
from simplecv.decode_plan import decode_runs
from simplecv.nvdec_color import FrameRgb, StreamFormat, probe_stream, rgb_from_frame

EncodedSample: TypeAlias = UInt8[ndarray, " b"] | bytes | memoryview
"""One access unit, usually a view into the Arrow buffer it was read from."""
PROBE_KEYFRAMES: int = 8
"""Keyframes ``open_stream`` probes at most for a described colour: GenRobot leaves up to five GOPs in a row undescribed."""
DISCARD: int = 4
"""FFmpeg's ``AV_PKT_FLAG_DISCARD``: torchcodec decodes the packet (later frames reference it) but never maps or copies its frame.
Without it every lead-in frame is copied out of the NVDEC surface: GSI DetNet loads 19 % fewer images per second (2026-12-02)."""


SEQUENCE_NAL_TYPES: dict[CatalogCodecName, frozenset[int]] = {"h264": frozenset({7}), "hevc": frozenset({32, 33})}
"""The NAL unit types that start a new coded sequence: H.264's SPS, HEVC's VPS and SPS."""


def sequence_header(codec: CatalogCodecName, sample: EncodedSample) -> bytes | None:
    """The sequence parameter sets an Annex B access unit carries (:data:`SEQUENCE_NAL_TYPES`), None when it carries none
    or the codec is AV1 (not checked)."""
    types: frozenset[int] | None = SEQUENCE_NAL_TYPES.get(codec)
    if types is None:
        return None
    shift, mask, first_vcl, last_vcl = (0, 0x1F, 1, 5) if codec == "h264" else (1, 0x3F, 0, 31)
    view: memoryview = memoryview(sample).cast("B")
    limit: int = 4096  # the parameter sets precede the first slice: read a prefix, widened until it holds that slice's start
    while True:
        units: list[bytes] = [unit for unit in view[:limit].tobytes().split(b"\x00\x00\x01")[1:] if unit]
        kinds: list[int] = [(unit[0] >> shift) & mask for unit in units]
        first_slice: int | None = next((index for index, kind in enumerate(kinds) if first_vcl <= kind <= last_vcl), None)
        if first_slice is not None or limit >= len(view):
            header: list[bytes] = [unit.rstrip(b"\x00") for unit, kind in zip(units[:first_slice], kinds, strict=False) if kind in types]
            return b"".join(header) or None
        limit *= 4


class PacketWindow:
    """One window of a stream's samples from a keyframe, decoded front to back in as many steps as the caller likes, frames
    addressed by position in ``packets``. As a context manager (or :meth:`close`) it resets the decoder and lets go of the
    packets and the frames not asked for."""

    def __init__(
        self,
        decoder: VideoPacketDecoder,
        packets: Sequence[EncodedSample],
        *,
        codec: CatalogCodecName | None = None,
        reopen: Callable[[], VideoPacketDecoder] | None = None,
    ) -> None:
        """``decoder``: a reset decoder of the window's stream. ``packets``: access units in decode order, the first a keyframe.
        ``codec`` and ``reopen`` (a fresh decoder of the stream), both or neither: at a keyframe whose SPS differs from the one
        before, the decoder is drained and reset, and the window goes on with ``reopen()``."""
        if (codec is None) != (reopen is None):
            raise ValueError("a packet window takes codec and reopen together")
        self.decoder: VideoPacketDecoder = decoder
        self.packets: Sequence[EncodedSample] = packets
        self.codec: CatalogCodecName | None = codec
        self.reopen: Callable[[], VideoPacketDecoder] | None = reopen
        self._sequence: bytes | None = None
        """The SPS fed last, while ``reopen`` is set."""
        self.fed: int = 0
        """Packets fed so far: the next step may ask for this position or later."""
        self._out: dict[int, RawFrame] = {}
        """Frames out of the decoder and not yet asked for."""
        self._inside: set[int] = set()
        """Positions fed without the discard flag whose frame is not out yet."""
        self._drained: bool = False
        self._closed: bool = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _take(self, frames: Iterable[RawFrame]) -> None:
        for frame in frames:
            if frame.pts is None:
                raise ValueError("the decoder returned a frame without the pts of its packet")
            self._out[frame.pts] = frame
            self._inside.discard(frame.pts)

    def _feed(self, position: int, keep: bool) -> None:
        sample: EncodedSample = self.packets[position]
        if self.codec is not None and self.reopen is not None and (header := sequence_header(self.codec, sample)) is not None:
            if self._sequence is not None and header != self._sequence:
                self._take(self.decoder.drain())  # the frames of the sequence before
                self.decoder.reset()
                self.decoder = self.reopen()
            self._sequence = header
        if keep:
            self._inside.add(position)
        self.fed = position + 1
        self._take(self.decoder.decode(Packet.from_bytes(memoryview(sample), pts=position, flags=0 if keep else DISCARD)))

    def frames(self, keep: Sequence[int]) -> Iterator[tuple[int, RawFrame]]:
        """The frames at ``keep`` (strictly increasing positions, each :meth:`reachable`), as they come out.

        Raises:
            ValueError: If the window is closed, ``keep`` is not strictly increasing, a position is not reachable, or the
                decoder returns no frame for it.
        """
        if self._closed:
            raise ValueError("the packet window is closed")
        if any(later <= earlier for earlier, later in pairwise(keep)):
            raise ValueError("a packet window decodes positions in strictly increasing order")
        if not keep:
            return
        if not all(self.reachable(position) for position in keep if position < self.fed) or keep[-1] >= len(self.packets):
            raise ValueError(f"positions {keep[0]}..{keep[-1]} are not ahead in a window of {len(self.packets)} packets fed to {self.fed}")
        for stale in [position for position in self._out if position < keep[0]]:
            del self._out[stale]
        wanted: set[int] = set(keep)
        for position in keep:
            while position not in self._out:
                if self.fed < len(self.packets):
                    # Past the last one asked for, the frame may be asked next: keep it.
                    self._feed(self.fed, self.fed in wanted or self.fed > keep[-1])
                elif not self._drained:
                    self._take(self.decoder.drain())
                    self._drained = True
                else:
                    raise ValueError(f"the decoder returned no frame for packet {position} of {len(self.packets)}")
            yield position, self._out.pop(position)

    def reachable(self, position: int) -> bool:
        """Whether a step may still ask for ``position``: not fed yet, or fed without the discard flag and not asked for."""
        return position >= self.fed or position in self._out or position in self._inside

    def close(self) -> None:
        """Reset the decoder for the next window, and let go of the packets and the frames not asked for."""
        if self._closed:
            return
        self._closed = True
        self.packets = ()
        self._out.clear()
        self._inside.clear()
        self.decoder.reset()


def decode_window(decoder: VideoPacketDecoder, packets: Sequence[EncodedSample], keep: set[int]) -> dict[int, RawFrame]:
    """The frames at ``keep`` (indices into ``packets``) of one :class:`PacketWindow`, read whole; the decoder is left reset."""
    with PacketWindow(decoder, packets) as window:
        return dict(window.frames(sorted(keep)))


class RunFormat(NamedTuple):
    """The format of one stream run (a stream of one segment) and how many of its keyframes were probed for it."""

    stream: StreamFormat
    probed: int

    @property
    def settled(self) -> bool:
        """Described, or :data:`PROBE_KEYFRAMES` keyframes probed without a description: probing further is pointless."""
        return self.stream.described or self.probed >= PROBE_KEYFRAMES


def probe_run(codec: CatalogCodecName, keyframes: Sequence[EncodedSample], previous: RunFormat | None = None) -> RunFormat:
    """The run's format, probing keyframes not probed before until one describes its colour or :data:`PROBE_KEYFRAMES` are spent.

    ``keyframes`` are the run's keyframes that ``previous`` (earlier calls' result, None at first) has not probed. A run whose
    first keyframes describe no colour (GenRobot) is not frozen as ``unknown``: a later call probes on. A described run costs
    one CPU decode in all.

    Raises:
        ValueError: If neither ``keyframes`` nor ``previous`` gives anything to go on.
    """
    if previous is not None and previous.settled:
        return previous
    fresh: Sequence[EncodedSample] = keyframes[: PROBE_KEYFRAMES - (previous.probed if previous is not None else 0)]
    if not fresh:
        if previous is None:
            raise ValueError("a stream run needs a keyframe to probe")
        return previous
    found: StreamFormat = probe_stream(codec, *[memoryview(sample) for sample in fresh])
    probed: int = len(fresh) + (previous.probed if previous is not None else 0)
    return RunFormat(found if previous is None or found.described else previous.stream, probed)


NVDEC_PIXEL_FORMATS: dict[CatalogCodecName, frozenset[str]] = {
    "h264": frozenset({"yuv420p", "yuvj420p"}),
    "hevc": frozenset({"yuv420p", "yuvj420p", "yuv420p10le"}),
    "av1": frozenset({"yuv420p", "yuvj420p", "yuv420p10le"}),
}
"""What :func:`open_stream` lets NVDEC decode; torchcodec decodes anything else on the CPU without saying so."""


def open_stream(codec: CatalogCodecName, device: torch.device, stream: StreamFormat) -> VideoPacketDecoder:
    """A packet decoder on ``device`` for a run of ``stream`` (from :func:`probe_run`), given the size and pixel format NVDEC
    needs up front.

    Raises:
        ValueError: If ``device`` is CUDA and NVDEC cannot decode the stream's pixel format.
    """
    if device.type == "cuda":
        if stream.pixel_format not in NVDEC_PIXEL_FORMATS[codec]:
            raise ValueError(f"NVDEC cannot decode {codec} {stream.pixel_format}; decode it on the cpu device")
        from simplecv.video_io import bind_cuda_device

        bind_cuda_device(str(device))
    return VideoPacketDecoder(stream.codec_parameters(codec), str(device))


class _OpenWindow(NamedTuple):
    span: int
    keyframe: int
    """Sample index of the window's first packet."""
    window: PacketWindow
    stream: StreamFormat
    """The format the window's frames convert with."""


class StreamFrames:
    """One stream run's RGB frames by sample index. The open window continues while frames are asked in sample order with no
    whole GOP skipped (each sample decodes once); any other frame opens a window on the keyframe before it. A window never
    crosses a span (``ChunkedVideoDecoder``: a chunk; a clip held whole: one span). The run's format is probed over the
    keyframes of the windows opened, in any order, until settled. Bind ``span_of`` and ``samples_from`` to the stream's
    source, not to an object that holds this one (a reference cycle)."""

    def __init__(
        self,
        codec: CatalogCodecName,
        device: torch.device,
        keyframes: Bool[ndarray, " n"],
        span_of: Callable[[int], int],
        samples_from: Callable[[int], Sequence[EncodedSample]],
        label: str,
    ) -> None:
        """``keyframes`` flags every sample of the stream; ``span_of`` gives a sample's span; ``samples_from`` loads the samples
        from a keyframe to the end of its span; ``label`` names the stream in errors."""
        self.codec: CatalogCodecName = codec
        self.device: torch.device = device
        self.span_of: Callable[[int], int] = span_of
        self.samples_from: Callable[[int], Sequence[EncodedSample]] = samples_from
        self.label: str = label
        self._keyframe_at: Int64[ndarray, " k"] = np.flatnonzero(keyframes).astype(np.int64)
        self._run: RunFormat | None = None
        self._probed: set[int] = set()
        """Keyframes (sample indices) probed for ``_run``, wherever the windows opened."""
        self._open_window: _OpenWindow | None = None
        self._decoder: tuple[tuple[int, int, str], VideoPacketDecoder] | None = None
        """The run's decoder and the (width, height, pixel format) it serves: reset between windows, rebuilt only for a new format."""

    def _keyframe_before(self, sample: int) -> int:
        at: int = int(np.searchsorted(self._keyframe_at, sample, side="right")) - 1
        if at < 0 or self.span_of(int(self._keyframe_at[at])) != self.span_of(sample):
            raise ValueError(f"{self.label}: sample {sample} is before the stream's first keyframe")
        return int(self._keyframe_at[at])

    def _open(self, sample: int) -> _OpenWindow:
        """The open window if it reaches ``sample`` without skipping a whole GOP, else a new one on the keyframe before it."""
        span: int = self.span_of(sample)
        keyframe: int = self._keyframe_before(sample)
        current: _OpenWindow | None = self._open_window
        if current is not None:
            # Same span, not behind the window, no whole GOP skipped, and the frame not yet handed out or discarded.
            ahead: bool = current.span == span and current.keyframe <= sample and keyframe - current.keyframe <= current.window.fed
            if ahead and current.window.reachable(sample - current.keyframe):
                return current
            self._close_window()
        samples: Sequence[EncodedSample] = self.samples_from(keyframe)
        if self._run is None or not self._run.settled:
            at: Int64[ndarray, " k"] = self._keyframe_at
            inside: Int64[ndarray, " u"] = at[(at >= keyframe) & (at < keyframe + len(samples))]
            unprobed: list[int] = [int(position) for position in inside if int(position) not in self._probed]
            taken: list[int] = unprobed[: PROBE_KEYFRAMES - (self._run.probed if self._run is not None else 0)]
            if taken:
                self._run = probe_run(self.codec, [samples[position - keyframe] for position in taken], self._run)
                self._probed.update(taken)
        if self._run is None:
            raise ValueError(f"{self.label}: no keyframe to probe in span {span}")
        stream: StreamFormat = self._run.stream
        built_for: tuple[int, int, str] = (stream.width, stream.height, stream.pixel_format)
        if self._decoder is None or self._decoder[0] != built_for:
            self._decoder = (built_for, open_stream(self.codec, self.device, stream))
        self._open_window = _OpenWindow(span, keyframe, PacketWindow(self._decoder[1], samples), stream)
        return self._open_window

    def rgb_at(self, samples: Sequence[int]) -> list[FrameRgb]:
        """RGB of ``samples`` (strictly increasing), in that order.

        Raises:
            ValueError: If a sample precedes the stream's first keyframe, or NVDEC cannot decode the stream's pixel format.
        """
        if not samples:
            return []
        if self.device.type == "cuda":
            from simplecv.video_io import bind_cuda_device

            bind_cuda_device(str(self.device))
        self._keyframe_before(samples[0])
        frames: list[FrameRgb] = []
        try:
            # decode_runs groups the samples one window reaches front to back; a window never crosses a span.
            for run in decode_runs(np.asarray(samples, dtype=np.int64), self._keyframe_at):
                for _, group in groupby(run.wanted.tolist(), key=self.span_of):
                    wanted: list[int] = list(group)
                    opened: _OpenWindow = self._open(wanted[0])
                    steps: list[int] = [sample - opened.keyframe for sample in wanted]
                    frames.extend(rgb_from_frame(raw, opened.stream) for _, raw in opened.window.frames(steps))
        except BaseException:
            self.close()  # a window that raised mid-decode is not continued
            raise
        return frames

    def _close_window(self) -> None:
        """Close the open window; the run's decoder stays, reset, for the next window."""
        opened, self._open_window = self._open_window, None
        if opened is not None:
            opened.window.close()

    def close(self) -> None:
        """Close the open window and let go of the decoder (and its NVDEC session); call it on the thread that decodes."""
        try:
            self._close_window()
        finally:
            self._decoder = None  # also when the reset raised (a faulted decoder)


def decode_rgb(
    codec: CatalogCodecName,
    device: torch.device,
    packets: Sequence[EncodedSample],
    keep: Sequence[int],
    keyframes: Sequence[bool] | None = None,
) -> UInt8[Tensor, "n 3 h w"]:
    """The RGB frames at ``keep`` (positions, in the order asked, repeats allowed) of one window that opens on a keyframe, on a
    fresh decoder with its own probe (from the window's keyframes when ``keyframes`` flags them, else from its first packet).
    """
    if not keep:
        raise ValueError("decode_rgb needs at least one position to keep")
    starts: list[EncodedSample] = [packets[0]] if keyframes is None else [packet for packet, key in zip(packets, keyframes, strict=True) if key]
    stream: StreamFormat = probe_run(codec, starts).stream
    frames: dict[int, RawFrame] = decode_window(open_stream(codec, device, stream), packets, set(keep))
    # Each frame converts once: the conversion corrects an NVDEC full-range frame in place, so a second one would correct it again.
    rgb: dict[int, FrameRgb] = {position: rgb_from_frame(frame, stream) for position, frame in frames.items()}
    return torch.stack([rgb[position] for position in keep])


__all__ = (
    "DISCARD",
    "NVDEC_PIXEL_FORMATS",
    "PROBE_KEYFRAMES",
    "EncodedSample",
    "PacketWindow",
    "RunFormat",
    "StreamFrames",
    "decode_rgb",
    "decode_window",
    "open_stream",
    "probe_run",
)
