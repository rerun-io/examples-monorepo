"""Decode only the frames a conversion selects from an HEVC video, plus the pictures they reference.

An iPhone wide ``.mov`` is HEVC with a temporal hierarchy: temporal layer 0 is the reference chain, layer 1 pictures
(TSA_R) are referenced only by layer 2, and layer 2 (TSA_N / RASL_N, half of all pictures) is referenced by nothing.
The raw conversion keeps every 6th frame, which lands on layers 0 and 1 only, so most packets never need decoding.

The rule (H.265 7.4.2.2 and the TSA / sub-layer non-reference definitions in clause 3), with ``T`` the highest
temporal id among the selected pictures:

- a picture never references a picture of a higher temporal id, so every packet above ``T`` is dropped;
- every packet below ``T`` is kept (a sub-layer non-reference picture may still be referenced by higher layers);
- at layer ``T`` an unselected picture is dropped unless a selected picture may reference it: a sub-layer
  non-reference picture (``*_N``) never is; a TSA picture references nothing at its own layer or above, and no later
  picture at its layer or above references an earlier one across it, so a selected non-TSA picture needs only the
  layer-``T`` reference pictures since the last TSA at or below ``T``.

Anything outside what the rule understands (another codec, Annex-B extradata, reserved NAL types, an access unit
whose slices disagree, missing or repeated timestamps, a frame count other than expected) makes
``open_selected_frame_decoder`` fall back to torchcodec's full ``VideoDecoder``. The kept packets go through
torchcodec's ``VideoPacketDecoder`` and ``ColorConverter``, the same NVDEC decoder and colour conversion
``VideoDecoder`` uses; frames are matched to their presentation index by their exact pts.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import torch
from jaxtyping import UInt8
from numpy import ndarray
from torch import Tensor
from torchcodec.decoders import ColorConverter, Demuxer, Packet, RawFrame, VideoCodecParameters, VideoDecoder, VideoPacketDecoder, VideoStream

_TSA_TYPES: frozenset[int] = frozenset({2, 3})
"""TSA_N and TSA_R."""
_KNOWN_VCL_TYPES: frozenset[int] = frozenset({*range(0, 10), *range(16, 22)})
"""Trailing, TSA, STSA, RADL and RASL pictures (0-9) and IRAP pictures (16-21); 10-15 and 22-31 are reserved."""


@dataclass(frozen=True, slots=True)
class PictureLayer:
    """What the rule reads from one coded picture's NAL unit header."""

    nal_type: int
    """``nal_unit_type`` of the picture's slices (0-21)."""
    temporal_id: int
    """``TemporalId`` (``nuh_temporal_id_plus1 - 1``)."""

    @property
    def is_reference(self) -> bool:
        """Whether a later picture of the same temporal layer may reference it (``*_R`` and IRAP types)."""
        return self.nal_type >= 16 or self.nal_type % 2 == 1

    @property
    def is_tsa(self) -> bool:
        """Whether it is a temporal sub-layer access picture."""
        return self.nal_type in _TSA_TYPES


def picture_layer(access_unit: UInt8[ndarray, "n"], length_size: int) -> PictureLayer | None:
    """Read the NAL type and temporal id of the picture in one length-prefixed (``hvcC``) access unit.

    Args:
        access_unit: One packet's bytes: NAL units, each behind a big-endian length of ``length_size`` bytes.
        length_size: Bytes per NAL length (``lengthSizeMinusOne + 1`` from the ``hvcC`` record).

    Returns:
        The layer of the access unit's slices, or ``None`` when it holds no slice (parameter sets, SEI only).

    Raises:
        ValueError: A NAL length runs past the packet, a slice has a reserved type, or two slices disagree.
    """
    layer: PictureLayer | None = None
    offset: int = 0
    while offset < len(access_unit):
        if offset + length_size + 2 > len(access_unit):
            raise ValueError(f"truncated NAL header at byte {offset} of a {len(access_unit)}-byte access unit")
        nal_length: int = int.from_bytes(access_unit[offset : offset + length_size].tobytes(), "big")
        header: int = offset + length_size
        if nal_length < 2 or header + nal_length > len(access_unit):
            raise ValueError(f"NAL length {nal_length} at byte {offset} runs past a {len(access_unit)}-byte access unit")
        nal_type: int = (int(access_unit[header]) >> 1) & 0x3F
        if nal_type < 32:
            if nal_type not in _KNOWN_VCL_TYPES:
                raise ValueError(f"reserved VCL NAL type {nal_type}")
            slice_layer: PictureLayer = PictureLayer(nal_type=nal_type, temporal_id=(int(access_unit[header + 1]) & 0x7) - 1)
            if layer is not None and slice_layer != layer:
                raise ValueError(f"slices of one picture disagree: {layer} vs {slice_layer}")
            layer = slice_layer
        offset = header + nal_length
    return layer


def packets_to_decode(layers: Sequence[PictureLayer | None], selected: Sequence[bool]) -> list[bool]:
    """Choose the packets to decode so that every selected picture decodes exactly as in a full decode.

    Args:
        layers: Each packet's picture layer in decode order (``None``: no slice, always kept).
        selected: Whether each packet's picture is one the caller wants, in the same order.

    Returns:
        Whether to send each packet to the decoder (module docstring for the rule).
    """
    top: int = max((layer.temporal_id for layer, wanted in zip(layers, selected, strict=True) if wanted and layer is not None), default=-1)
    keep: list[bool] = [False] * len(layers)
    # Layer-``top`` reference pictures since the last TSA at or below ``top``: what a selected non-TSA picture may need.
    since_tsa: list[int] = []
    for index, (layer, wanted) in enumerate(zip(layers, selected, strict=True)):
        if layer is None or wanted or layer.temporal_id < top:
            keep[index] = True
        if layer is None or layer.temporal_id > top:
            continue
        if layer.is_tsa:
            since_tsa = [index] if layer.temporal_id == top and layer.is_reference else []
            continue
        if layer.temporal_id != top:
            continue
        if wanted:
            for needed in since_tsa:
                keep[needed] = True
        if layer.is_reference:
            since_tsa.append(index)
    return keep


@runtime_checkable
class FrameSource(Protocol):
    """Decoded RGB frames by presentation index, requested in increasing order."""

    def frames_at(self, indices: list[int]) -> UInt8[Tensor, "n h w 3"]:
        """Return the frames at ``indices`` (presentation order), stacked."""
        ...


@dataclass(slots=True)
class FullFrameDecoder:
    """Every packet decoded by torchcodec's ``VideoDecoder`` (exact seek): the fallback, and the reference."""

    decoder: VideoDecoder
    """The wrapped decoder."""

    def frames_at(self, indices: list[int]) -> UInt8[Tensor, "n h w 3"]:
        """Return the frames at ``indices``."""
        return self.decoder.get_frames_at(indices).data


@dataclass(slots=True)
class SelectedFrameDecoder:
    """Feeds only the kept packets to an NVDEC (or CPU) packet decoder and converts only the selected frames."""

    mov_path: Path
    """Video file."""
    keep_pts: frozenset[int]
    """pts of the packets to decode."""
    rank_of_pts: dict[int, int]
    """Presentation index of every packet's pts."""
    selected: frozenset[int]
    """Presentation indices the caller will request."""
    device: str
    """Decode and colour-conversion device."""
    packets: Iterator[Packet] = field(init=False)
    """Video packets in decode order."""
    decoder: VideoPacketDecoder = field(init=False)
    """The codec, fed the kept packets in decode order."""
    converter: ColorConverter = field(init=False)
    """YUV -> RGB on ``device``, applying the stream's rotation like ``VideoDecoder``."""
    ready: dict[int, UInt8[Tensor, "h w 3"]] = field(init=False, default_factory=dict)
    """Converted selected frames not requested yet, by presentation index."""
    drained: bool = field(init=False, default=False)
    """The demuxer ran out and the codec was drained."""

    def __post_init__(self) -> None:
        demuxer: Demuxer = Demuxer(self.mov_path, streams=0)
        stream = demuxer.streams[0]
        if not isinstance(stream, VideoStream):
            raise TypeError(f"stream 0 of {self.mov_path} is not a video stream")
        self.decoder = VideoPacketDecoder(stream.codec_parameters, device=self.device, num_ffmpeg_threads=0)
        self.converter = ColorConverter(device=self.device)
        self.packets = iter(demuxer)

    def frames_at(self, indices: list[int]) -> UInt8[Tensor, "n h w 3"]:
        """Decode forward until every frame of ``indices`` is converted, then return them stacked.

        Raises:
            ValueError: An index is not one of the selected frames.
            IndexError: The stream ended before an index was produced.
        """
        unknown: list[int] = [index for index in indices if index not in self.selected]
        if unknown:
            raise ValueError(f"frames {unknown} were not selected when the decoder was opened")
        while not all(index in self.ready for index in indices):
            if self.drained:
                raise IndexError(f"the stream ended before frames {[index for index in indices if index not in self.ready]}")
            packet: Packet | None = next(self.packets, None)
            if packet is None:
                self._take(self.decoder.drain())
                self.drained = True
            elif packet.pts in self.keep_pts:
                self._take(self.decoder.decode(packet))
        return torch.stack([self.ready.pop(index) for index in indices])

    def _take(self, raw_frames: list[RawFrame]) -> None:
        """Convert the decoder's output frames that were selected; reference-only frames are dropped unconverted."""
        for raw_frame in raw_frames:
            if raw_frame.pts is None:
                raise ValueError("the decoder returned a frame without pts")
            rank: int = self.rank_of_pts[raw_frame.pts]
            if rank in self.selected:
                self.ready[rank] = self.converter.convert(raw_frame).data.permute(1, 2, 0)


@dataclass(frozen=True, slots=True)
class DecodePlan:
    """Which packets a selected-frame decode sends to the codec, or why it falls back to a full decode."""

    keep_pts: frozenset[int]
    """pts of the packets to decode (empty on fallback)."""
    rank_of_pts: dict[int, int]
    """Presentation index of every packet's pts (empty on fallback)."""
    total_packets: int
    """Video packets in the stream."""
    fallback_reason: str | None
    """Why the stream is decoded whole, or ``None`` when the plan applies."""


def plan_selected_decode(mov_path: Path, selected_indices: Sequence[int], expected_frames: int) -> DecodePlan:
    """Read the stream's packet headers (no decode) and choose the packets the selected frames need.

    Args:
        mov_path: Video file; its first stream is the video.
        selected_indices: Presentation indices the conversion will request.
        expected_frames: Frame count the caller's clock recovery found; any other count falls back.

    Returns:
        The plan, or a fallback with its reason.
    """

    def fallback(reason: str, total: int = 0) -> DecodePlan:
        return DecodePlan(keep_pts=frozenset(), rank_of_pts={}, total_packets=total, fallback_reason=reason)

    demuxer: Demuxer = Demuxer(mov_path, streams=0)
    stream = demuxer.streams[0]
    if not isinstance(stream, VideoStream):
        return fallback("stream 0 is not video")
    parameters: VideoCodecParameters = stream.codec_parameters
    extradata: bytes | None = parameters.extradata
    if parameters.codec != "hevc":
        return fallback(f"codec {parameters.codec}, not hevc")
    if extradata is None or len(extradata) < 23 or extradata[0] != 1:
        return fallback("no hvcC record (Annex-B or missing extradata)")
    length_size: int = (extradata[21] & 0x3) + 1
    pts_values: list[int] = []
    layers: list[PictureLayer | None] = []
    for packet in demuxer:
        if packet.pts is None:
            return fallback("a packet without pts")
        pts_values.append(packet.pts)
        try:
            layers.append(picture_layer(np.asarray(packet.data.numpy(), dtype=np.uint8), length_size))
        except ValueError as error:
            return fallback(f"packet {len(layers)}: {error}", len(pts_values))
    if len(set(pts_values)) != len(pts_values):
        return fallback("repeated pts", len(pts_values))
    if len(pts_values) != expected_frames:
        return fallback(f"{len(pts_values)} packets, expected {expected_frames} frames", len(pts_values))
    rank_of_pts: dict[int, int] = {pts: rank for rank, pts in enumerate(sorted(pts_values))}
    wanted: frozenset[int] = frozenset(selected_indices)
    if not wanted <= set(range(len(pts_values))):
        return fallback("a selected index outside the stream", len(pts_values))
    keep: list[bool] = packets_to_decode(layers, [rank_of_pts[pts] in wanted for pts in pts_values])
    return DecodePlan(
        keep_pts=frozenset(pts for pts, kept in zip(pts_values, keep, strict=True) if kept),
        rank_of_pts=rank_of_pts,
        total_packets=len(pts_values),
        fallback_reason=None,
    )


def open_selected_frame_decoder(mov_path: Path, selected_indices: Sequence[int], expected_frames: int, device: str) -> FrameSource:
    """Open the cheapest decoder that returns the selected frames pixel-identical to a full decode.

    Args:
        mov_path: Video file.
        selected_indices: Presentation indices that will be requested, in increasing order.
        expected_frames: The stream's frame count from the caller's packet timestamps.
        device: torchcodec device (``"cuda"`` for NVDEC, ``"cpu"``).

    Returns:
        A selected-frame decoder, or the full ``VideoDecoder`` when the stream is outside the rule (reason printed).
    """
    plan: DecodePlan = plan_selected_decode(mov_path, selected_indices, expected_frames)
    if plan.fallback_reason is None:
        print(f"[prompt-da] decoding {len(plan.keep_pts)} of {plan.total_packets} packets (HEVC temporal layers)")
        return SelectedFrameDecoder(
            mov_path=mov_path, keep_pts=plan.keep_pts, rank_of_pts=plan.rank_of_pts, selected=frozenset(selected_indices), device=device
        )
    print(f"[prompt-da] decoding every packet: {plan.fallback_reason}")
    decoder: VideoDecoder = VideoDecoder(mov_path, device=device, seek_mode="exact", dimension_order="NHWC", num_ffmpeg_threads=0)
    if decoder.metadata.num_frames != expected_frames:
        raise AssertionError(f"torchcodec reports {decoder.metadata.num_frames} frames but packet timestamps contain {expected_frames}")
    return FullFrameDecoder(decoder=decoder)


__all__ = (
    "DecodePlan",
    "FrameSource",
    "FullFrameDecoder",
    "PictureLayer",
    "SelectedFrameDecoder",
    "open_selected_frame_decoder",
    "packets_to_decode",
    "picture_layer",
    "plan_selected_decode",
)
