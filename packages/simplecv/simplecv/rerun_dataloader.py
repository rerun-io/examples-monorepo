"""The Rerun catalog dataloader's NVDEC column decoder, over the chunked reader (:mod:`simplecv.catalog_video_reader`), and keyed
decoders (NVDEC and the dataloader's CPU decoder) whose values name the segment and index they answer.

Import this module explicitly: it needs ``rerun-sdk``'s ``dataloader`` extra, which only the catalog lanes install, so
it must never be re-exported from ``simplecv/__init__.py``.

Upstream's video decoder (rerun-io/reality PR #2893) wraps each sample's keyframe window into its own in-memory MP4
and is slower than dav1d, with no decode-session reuse across calls. ``SegmentNvdecDecoder`` instead decodes from
GOP-aligned chunks of the segment on one GPU decoder per chunk.

``KeyedBatchNvdecDecoder`` instead decodes the GOP windows the dataloader fetched (it declares the ``is_keyframe`` sibling, as
``VideoFrameDecoder`` does): no per-segment index queries, no ``DatasetEntry``, so it pickles. Prefer it for curated training.

TODO(rerun#upstream): delete this module once the dataloader decodes video fast enough on its own. Holding a
``DatasetEntry`` makes ``SegmentNvdecDecoder`` unpicklable (so ``num_workers`` must stay 0), and the cached CUDA decoder does not
survive ``decode_threads > 1``.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from threading import local
from time import perf_counter
from typing import Generic, Literal, NamedTuple, TypeAlias, TypeVar

import numpy as np
import pyarrow as pa
import torch
from jaxtyping import Bool, Shaped, UInt8
from numpy import ndarray
from rerun.catalog import DatasetEntry
from rerun.experimental.dataloader import ColumnDecoder, DecodeRequest, FieldBatch, VideoFrameDecoder, Yuv420Frame
from torch import Tensor
from torchcodec.decoders import ColorConverter, Packet, RawFrame, VideoCodecParameters, VideoPacketDecoder

from simplecv.catalog_video import packet_views
from simplecv.catalog_video_codec import CatalogCodecName
from simplecv.catalog_video_reader import ChunkedVideoDecoder, open_decoders

TimedeltaNs: TypeAlias = Shaped[ndarray, " n_samples"]
"""Catalog index values in timeline order, preserving the timeline dtype."""
FrameRgbChw: TypeAlias = UInt8[Tensor, "3 h w"]
"""One decoded frame, channels-first RGB on the decoder's device."""
RECOMMENDED_FETCH_BLOCK_SIZE: int = 1024
"""Recommended samples per query when a decoder ignores the shipped payloads."""
DecodedT = TypeVar("DecodedT")


class SegmentNvdecDecoder(ColumnDecoder[Tensor]):
    """Serve a fetched request block from the segment's chunked decoder (:mod:`simplecv.catalog_video_reader`).

    The base-class defaults (no ``prior_keyframe_path``) make the dataloader ship each grid slot as a point read; the
    shipped bytes are ignored, the frames come from GOP-aligned chunks of the segment instead, so memory is a few
    chunks whatever the segment's length.
    """

    def __init__(
        self,
        dataset: DatasetEntry,
        entity: str,
        timeline: str,
        device: torch.device,
        *,
        max_frames_per_call: int | None = None,
        transform: Callable[[UInt8[Tensor, "n 3 h w"]], Tensor] | None = None,
    ) -> None:
        """Bind the decoder to one dataset's video column.

        Args:
            dataset: Rerun catalog dataset entry the segments come from.
            entity: Entity path of the ``VideoStream`` column.
            timeline: A temporal or a sequence timeline.
            device: ``cuda`` decodes on NVDEC; take it from :func:`simplecv.catalog_video_reader.select_decode_device`.
            max_frames_per_call: Decode a fetched block at most this many frames at a time (None: one call per segment run).
                A 1,024-frame block of 1080p RGB is 6.4 GB on the device; slices bound that peak.
            transform: Applied on the device to each decoded slice (``n 3 h w`` uint8) before results are kept, e.g. to reduce
                frames to what the consumer needs; its output's first dimension must stay ``n``.
        """
        if max_frames_per_call is not None and max_frames_per_call < 1:
            raise ValueError("max_frames_per_call must be positive")
        self._max_frames: int | None = max_frames_per_call
        self._transform: Callable[[UInt8[Tensor, "n 3 h w"]], Tensor] | None = transform
        self._dataset = dataset
        self._entity = entity
        self._timeline = timeline
        self._device = device
        self._segment_id: str | None = None
        self.decoder: ChunkedVideoDecoder | None = None
        """The current segment's decoder; its ``reader`` relays the stored samples (``relay_video``)."""
        self.query_seconds: float = 0.0
        """Index query and reader setup, per segment."""
        self.decode_seconds: float = 0.0
        """Chunk fetches and GPU decode."""
        self.query_count: int = 0
        self.times: TimedeltaNs = np.empty(0, dtype="timedelta64[ns]")
        """The current segment's sample index values, in the timeline's dtype."""

    def _ensure_segment(self, segment_id: str) -> ChunkedVideoDecoder:
        if segment_id != self._segment_id or self.decoder is None:
            started: float = perf_counter()
            self.decoder = open_decoders(self._dataset, segment_id, [self._entity], self._timeline, self._device)[0]
            self.times = self.decoder.index.times
            self.query_seconds += perf_counter() - started
            self.query_count += 1
            self._segment_id = segment_id
        return self.decoder

    def decode_at(self, index_value: int | np.datetime64 | np.timedelta64, segment_id: str) -> FrameRgbChw | None:
        """Return a segment's latest frame at or before an index value."""
        decoder: ChunkedVideoDecoder = self._ensure_segment(segment_id)
        frame_index: int = int(np.searchsorted(self.times, index_value, side="right")) - 1
        if frame_index < 0:
            return None
        started: float = perf_counter()
        frame_chw: FrameRgbChw = decoder.get_frame_at(frame_index)
        self.decode_seconds += perf_counter() - started
        return frame_chw

    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> Sequence[Tensor | None]:
        """Decode one aligned result per request in a fetched field block: an RGB ``FrameRgbChw``, or its ``transform``.

        Contiguous same-segment requests share one ``get_frames_at`` call, so a block costs one codec pass per segment
        instead of one seek per request.
        """
        del batch  # decoded from the segment's chunks, not the fetched point reads
        decoded: list[Tensor | None] = [None] * len(requests)
        start: int = 0
        while start < len(requests):
            segment_id: str = requests[start].segment_id
            stop: int = start
            while stop < len(requests) and requests[stop].segment_id == segment_id:
                stop += 1
            decoder: ChunkedVideoDecoder = self._ensure_segment(segment_id)
            positions: list[int] = []
            frame_indices: list[int] = []
            for position in range(start, stop):
                frame_index: int = int(np.searchsorted(self.times, requests[position].index_value, side="right")) - 1
                if frame_index >= 0:
                    positions.append(position)
                    frame_indices.append(frame_index)
            step: int = self._max_frames or max(len(frame_indices), 1)
            for first in range(0, len(frame_indices), step):
                started: float = perf_counter()
                frames_nchw: Tensor = decoder.get_frames_at(frame_indices[first : first + step])
                if self._transform is not None:
                    frames_nchw = self._transform(frames_nchw)
                self.decode_seconds += perf_counter() - started
                for row, position in enumerate(positions[first : first + step]):
                    decoded[position] = frames_nchw[row]
            start = stop
        return decoded


@dataclass(slots=True, frozen=True)
class TimedFrame:
    """One decoded camera frame and the grid timestamp (ns on the index timeline) it answers."""

    t_ns: int
    """Grid timestamp the frame was asked for, in nanoseconds on the index timeline."""
    rgb: FrameRgbChw
    """The segment's latest frame at or before ``t_ns``, channels-first RGB on the decoder's device."""


class TimedNvdecDecoder(SegmentNvdecDecoder):
    """``SegmentNvdecDecoder`` whose values also carry the grid timestamp; the dataloader sample has none.

    The index values must come from a duration timeline (or a plain nanosecond
    count); a timestamp timeline would need its own epoch handling.
    """

    # pyrefly: ignore  # bad-override — the base decodes to Tensor; the dataloader only moves the value into the sample dict.
    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> list[TimedFrame | None]:
        """Pair each decoded frame with the grid timestamp its request asked for; slots before the first sample stay None."""
        frames: Sequence[FrameRgbChw | None] = super().decode(batch, requests)
        return [
            None if frame is None else TimedFrame(t_ns=int(np.asarray(request.index_value).astype("timedelta64[ns]").astype(np.int64)), rgb=frame)
            for request, frame in zip(requests, frames, strict=True)
        ]


@dataclass(slots=True, frozen=True)
class KeyedFrame(Generic[DecodedT]):
    """One decoded value with the catalog key it answers; dataloader samples carry no key of their own."""

    segment_id: str
    index: int
    """The request's index value on an integer timeline (e.g. ``frame_index``)."""
    image: DecodedT
    """The decoded value: a ``Tensor`` from ``KeyedNvdecDecoder`` (the frame, or its ``transform``, on the decoder's device), a
    ``Yuv420Frame`` from ``KeyedVideoFrameDecoder``."""


class KeyedNvdecDecoder(SegmentNvdecDecoder):
    """``SegmentNvdecDecoder`` whose values also name their segment and integer index, so a consumer can join per-frame labels."""

    # pyrefly: ignore  # bad-override — the base decodes to Tensor; the dataloader only moves the value into the sample dict.
    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> list[KeyedFrame[Tensor] | None]:
        """Pair each decoded frame with its request's segment and index; slots before the first sample stay None."""
        frames: Sequence[Tensor | None] = super().decode(batch, requests)
        return [
            None if frame is None else KeyedFrame(segment_id=request.segment_id, index=int(request.index_value), image=frame)
            for request, frame in zip(requests, frames, strict=True)
        ]


class KeyedVideoFrameDecoder(VideoFrameDecoder[Literal["yuv420p"]]):
    """The dataloader's CPU ``VideoFrameDecoder`` (``yuv420p``) whose values also name their segment and integer index."""

    # pyrefly: ignore  # bad-override — the base decodes to Yuv420Frame; the dataloader only moves the value into the sample dict.
    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> list[KeyedFrame[Yuv420Frame] | None]:
        """Pair each decoded frame with its request's segment and index; samples the decoder cannot answer stay None."""
        frames: Sequence[Yuv420Frame | None] = super().decode(batch, requests)
        return [
            None if frame is None else KeyedFrame(segment_id=request.segment_id, index=int(request.index_value), image=frame)
            for request, frame in zip(requests, frames, strict=True)
        ]


FramesRgb: TypeAlias = UInt8[Tensor, "n 3 h w"]
"""Decoded frames, channels-first RGB on the decoder's device."""
FrameRgb: TypeAlias = UInt8[Tensor, "3 h w"]
"""One of them."""
NetImages: TypeAlias = Shaped[Tensor, "n *image"]
"""``transform``'s output for ``n`` frames (the RGB frames themselves without one)."""
NetImage: TypeAlias = Shaped[Tensor, "*image"]
"""One frame of it, the value ``KeyedBatchNvdecDecoder`` returns."""


class KeyedBatchNvdecDecoder(ColumnDecoder[NetImage]):
    """Decode the GOP windows the dataloader fetched (NVDEC on a ``cuda`` device); each value names its segment and integer index.

    It declares the ``is_keyframe`` sibling as ``VideoFrameDecoder`` does, so the loader fetches each sample's window from its prior
    keyframe through the sample, each GOP once per block. Per segment of a block, each contiguous run of those windows goes through
    ``decode_window`` on a fresh torchcodec ``VideoPacketDecoder`` (its NVDEC session from torchcodec's cache), one access unit per
    packet: no container, no PyAV. It never queries the catalog and holds no ``DatasetEntry``, so it pickles (the stream format is
    probed again in the new process).
    A request whose window does not start at a keyframe (a sample before the stream's first keyframe) decodes to None.
    """

    prior_keyframe_path = VideoFrameDecoder.prior_keyframe_path

    def __init__(
        self,
        codec: CatalogCodecName,
        device: torch.device,
        *,
        max_frames_per_call: int | None = None,
        transform: Callable[[FramesRgb], NetImages] | None = None,
    ) -> None:
        """Args:
        codec: Codec of the column's samples.
        device: ``cuda`` decodes on NVDEC.
        max_frames_per_call: Frames converted to RGB at once; bounds the RGB peak before ``transform``.
        transform: Applied on the device to each converted slice (``n 3 h w`` uint8); its output's first dimension must stay ``n``.
        """
        if max_frames_per_call is not None and max_frames_per_call < 1:
            raise ValueError("max_frames_per_call must be positive")
        self.device: torch.device = device
        self.max_frames: int | None = max_frames_per_call
        self.transform: Callable[[FramesRgb], NetImages] | None = transform
        self._decoders: _Decoders = _Decoders(codec, device)

    # pyrefly: ignore  # bad-override — the base decodes to the image; the dataloader only moves the value into the sample dict.
    def decode(self, batch: FieldBatch, requests: Sequence[DecodeRequest]) -> list[KeyedFrame[NetImage] | None]:
        """One decode pass per segment run of ``requests`` (they arrive grouped by segment)."""
        decoded: list[KeyedFrame[NetImage] | None] = [None] * len(requests)
        for _, run in groupby(range(len(requests)), key=lambda position: requests[position].segment_id):
            group: list[int] = [position for position in run if requests[position].starts_at_keyframe]
            if group:
                self._decode_segment(batch, requests, group, decoded)
        return decoded

    def _decode_segment(
        self, batch: FieldBatch, requests: Sequence[DecodeRequest], group: list[int], decoded: list[KeyedFrame[NetImage] | None]
    ) -> None:
        segment: str = requests[group[0]].segment_id
        fetched: _FetchedPackets = _FetchedPackets.of(batch, requests, group)
        wanted: set[int] = {requests[position].output_row_indices[0] for position in group} & set(fetched.rows)
        if not wanted:
            return
        decoder: VideoPacketDecoder = self._decoders.decoder(fetched.packets[0])
        frames: dict[int, RawFrame] = {}
        for rows, packets in fetched.windows():
            window: dict[int, RawFrame] = decode_window(decoder, packets, keep={i for i, row in enumerate(rows) if row in wanted})
            frames.update((rows[i], frame) for i, frame in window.items())
        if missing := wanted - frames.keys():
            raise ValueError(f"{segment}: the decoder returned no frame for {len(missing)} wanted samples")
        self._decoders.check(segment, next(iter(frames.values())))
        images: dict[int, NetImage] = self._to_images(frames)
        for position in group:
            request: DecodeRequest = requests[position]
            if request.output_row_indices[0] in images:
                decoded[position] = KeyedFrame(segment_id=segment, index=int(request.index_value), image=images[request.output_row_indices[0]])

    def _to_images(self, frames: dict[int, RawFrame]) -> dict[int, NetImage]:
        """RGB on the device, ``max_frames`` at a time, through ``transform``."""
        rows: list[int] = sorted(frames)
        step: int = self.max_frames or len(rows)
        images: dict[int, NetImage] = {}
        for at in range(0, len(rows), step):
            part: list[int] = rows[at : at + step]
            rgb: FramesRgb = torch.stack([self._decoders.to_rgb(frames[row]) for row in part])
            out: NetImages = self.transform(rgb) if self.transform is not None else rgb
            images.update(zip(part, out.unbind(0), strict=True))
        return images


EncodedSample: TypeAlias = UInt8[ndarray, " b"]
"""One access unit of the video column, viewed in its Arrow buffer."""
_DISCARD: int = 4
"""FFmpeg's ``AV_PKT_FLAG_DISCARD``: torchcodec decodes the packet (later frames reference it) but never maps or copies its frame.
Without it every lead-in frame is copied out of the NVDEC surface: GSI DetNet loads 19 % fewer images per second (2026-12-02)."""


def decode_window(decoder: VideoPacketDecoder, packets: Sequence[EncodedSample], keep: set[int]) -> dict[int, RawFrame]:
    """Decode one window from its keyframe, as after a seek: every packet, then drain and reset.

    Args:
        decoder: A packet decoder of the window's stream; left reset for the next window.
        packets: The window's access units in decode order, the first a keyframe.
        keep: Indices into ``packets`` whose frames are wanted; the others are decoded (later frames reference them) but discarded.

    Returns:
        The kept frames, keyed by their packet's index.
    """
    frames: list[RawFrame] = []
    for index, sample in enumerate(packets):
        frames += decoder.decode(Packet.from_bytes(memoryview(sample), pts=index, flags=0 if index in keep else _DISCARD))
    frames += decoder.drain()
    decoder.reset()
    kept: dict[int, RawFrame] = {}
    for frame in frames:
        if frame.pts is None:
            raise ValueError("the decoder returned a frame without the pts of its packet")
        kept[frame.pts] = frame
    return kept


@dataclass(frozen=True, slots=True)
class _FetchedPackets:
    """One segment's fetched rows that hold a sample, in timeline order, with their access units."""

    rows: list[int]
    """Batch rows, ascending."""
    packets: list[EncodedSample]
    """The access unit of each row."""
    window_starts: set[int]
    """Rows where a request's window opens (on a keyframe)."""

    @staticmethod
    def of(batch: FieldBatch, requests: Sequence[DecodeRequest], group: list[int]) -> "_FetchedPackets":
        rows: list[int] = sorted({row for position in group for row in requests[position].decode_row_indices})
        window_starts: set[int] = {requests[position].decode_row_indices[0] for position in group}
        column: pa.Array = batch.rows(rows[0], rows[-1] + 1).take(pa.array([row - rows[0] for row in rows], type=pa.int64()))
        # Rows another field of the block needed carry no sample of this one.
        present: Bool[ndarray, " r"] = np.asarray(column.is_valid()) & (np.diff(np.asarray(column.offsets, dtype=np.int64)) > 0)
        kept: list[int] = [row for row, ok in zip(rows, present.tolist(), strict=True) if ok]
        packets: list[EncodedSample] = packet_views(pa.chunked_array([column.filter(pa.array(present))]))
        if len(packets) != len(kept) or not kept or kept[0] not in window_starts:
            raise ValueError(
                f"{requests[group[0]].segment_id}: the fetched windows hold {len(packets)} samples for {len(kept)} rows and must open on a keyframe"
            )
        return _FetchedPackets(kept, packets, window_starts)

    def windows(self) -> Iterator[tuple[list[int], list[EncodedSample]]]:
        """Contiguous runs of rows, each from a window start: where rows were not fetched the next run opens on a keyframe."""
        breaks: list[int] = [i for i in range(1, len(self.rows)) if self.rows[i] != self.rows[i - 1] + 1]
        for first, end in zip([0, *breaks], [*breaks, len(self.rows)], strict=True):
            if self.rows[first] not in self.window_starts:
                raise ValueError(f"fetched rows resume at row {self.rows[first]}, which opens no window")
            yield self.rows[first:end], self.packets[first:end]


def limit_range(frame: RawFrame) -> None:
    """Rescale a full-range 8-bit frame's Y, U and V planes, in place, to limited range (Y 16-235, chroma 16-240)."""
    if frame.bit_depth != 8:
        raise ValueError(f"full-range {frame.bit_depth}-bit NVDEC frames have no range fix")
    planes: tuple[UInt8[Tensor, "rows cols"], ...] = tuple(frame.planes)
    planes[0].copy_((planes[0].float() * (219.0 / 255.0) + 16.0).round().to(torch.uint8))
    for chroma in planes[1:]:
        chroma.copy_(((chroma.float() - 128.0) * (224.0 / 255.0) + 128.0).round().to(torch.uint8))


class _StreamFormat(NamedTuple):
    """What NVDEC needs before the first packet: a frame size and pixel format. They choose the NVDEC surface format and pass its
    capability check; the decoder itself takes each stream's real size from the bitstream."""

    width: int
    height: int
    pixel_format: str
    bit_depth: int
    """Compared against every run's frames: another depth needs another surface format."""
    color_space: str
    """The stream's matrix, as the CPU decoder reads it (``smpte170m``, ``bt709``, ...; ``unknown`` converts as BT.601)."""
    color_range: str
    """``tv`` (limited) or ``pc`` (full), as the CPU decoder reads it: NVDEC reports AV1 full range as ``tv`` (see ``to_rgb``)."""


class _Decoders:
    """Packet decoders for one column, a fresh one per segment run.

    torchcodec keeps a packet decoder's NVDEC session across ``reset`` and does not rebuild it when the next stream has another
    frame size (ARKitScenes mixes 1920x1440 and 1440x1920), so decoders are not reused across segments. A fresh decoder still
    reuses an NVDEC session, from torchcodec's own cache, keyed by the stream's real format (as fast as reuse on GSI).

    NVDEC needs the frame size and pixel format up front: without them torchcodec picks no NVDEC surface format and decodes on the
    CPU, silently. So the format is read once from a keyframe (``probe``), every run checks its frames (``check``), and a frame
    decoded on the CPU raises. Nothing here survives pickling: a copy in another process probes again.
    """

    def __init__(self, codec: CatalogCodecName, device: torch.device) -> None:
        self.codec: CatalogCodecName = codec
        self.device: torch.device = device
        self.stream_format: _StreamFormat | None = None
        self._converters: local = local()

    def __getstate__(self) -> tuple[CatalogCodecName, torch.device]:
        return self.codec, self.device

    def __setstate__(self, state: tuple[CatalogCodecName, torch.device]) -> None:
        self.__init__(*state)

    def decoder(self, keyframe: EncodedSample) -> VideoPacketDecoder:
        """A packet decoder on the device for the stream that ``keyframe`` opens (its format probed the first time)."""
        if self.device.type == "cuda":
            from simplecv.video_io import bind_cuda_device

            bind_cuda_device(str(self.device))
        if self.stream_format is None:
            self.stream_format = self.probe(keyframe)
        stream_format: _StreamFormat = self.stream_format
        parameters = VideoCodecParameters(
            self.codec, time_base=Fraction(1, 1), width=stream_format.width, height=stream_format.height, pixel_format=stream_format.pixel_format
        )
        return VideoPacketDecoder(parameters, str(self.device))

    def to_rgb(self, frame: RawFrame) -> FrameRgb:
        """RGB on the device with the stream's own range and matrix.

        torchcodec 1.0 takes an NVDEC frame's range and matrix from nvcuvid, which reports AV1 full range as limited (ARKitScenes:
        up to 21/255 off, luma too). Such a frame's planes are rescaled to limited range in place, so ``ColorConverter`` converts
        them right (within 2/255 of the CPU decoder). A matrix it would get wrong has no such fix and raises.
        """
        stream_format: _StreamFormat | None = self.stream_format
        if stream_format is not None and frame.storage_cuda is not None:
            if stream_format.color_space not in ("unknown", "unspecified") and frame.color_space != stream_format.color_space:
                raise ValueError(f"NVDEC reports matrix {frame.color_space}, the stream is {stream_format.color_space}")
            if stream_format.color_range == "pc" and frame.color_range == "tv":
                limit_range(frame)
        if not hasattr(self._converters, "converter"):
            self._converters.converter = ColorConverter(str(self.device))
        return self._converters.converter.convert(frame).data

    def probe(self, keyframe: EncodedSample) -> _StreamFormat:
        """The stream's format, from one CPU decode of a keyframe (never a training frame)."""
        probe = VideoPacketDecoder(VideoCodecParameters(self.codec, time_base=Fraction(1, 1)), "cpu")
        frame: RawFrame = decode_window(probe, [keyframe], keep={0})[0]
        return _StreamFormat(frame.width, frame.height, frame.pixel_format, frame.bit_depth, frame.color_space, frame.color_range)

    def check(self, segment: str, frame: RawFrame) -> None:
        """Raise if ``frame`` was decoded on the CPU; forget the format if the stream's bit depth differs, so the next run probes again."""
        if self.device.type == "cuda" and frame.storage_cuda is None:
            raise RuntimeError(f"{segment}: torchcodec decoded on the CPU although {self.device} was asked for ({self.stream_format})")
        if self.stream_format is not None and frame.bit_depth != self.stream_format.bit_depth:
            self.stream_format = None
