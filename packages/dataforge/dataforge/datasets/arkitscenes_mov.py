"""MOV track remuxing and QuickTime timed-metadata framing."""

import functools
import struct
import subprocess
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import rerun as rr
from jaxtyping import Float64
from rerun.experimental import Mp4Reader

from dataforge.video_encoding import AV1_GOP, _nvenc_args, nvenc_session_failure, require_av1_nvenc, resolve_ffmpeg, run_nvenc

AV1_CQ: int = 30
"""The video encode's constant quality (``-cq``), also logged as ``property:camera_source:cq``."""
AV1_SETTINGS: tuple[str, ...] = tuple(_nvenc_args(gop=AV1_GOP, cq=AV1_CQ))
"""The video encode, dataforge's: NVENC preset p4, no B-frames, a keyframe every ``AV1_GOP`` frames (1 s wide, 6 s
ultrawide; NVENC's default was 250). On 47670311's wide track p4/p5/p7 scored the same SSIM (0.95589) and PSNR
(28.4995 dB) at ~100 MB; p4 encodes 42% faster. dataforge has no software AV1 fallback (``video_encoding.require_av1_nvenc``)."""


@dataclass(frozen=True, slots=True)
class VideoSamples:
    """One prepared single-track MP4 video asset."""

    path: Path
    """Path to a prepared single-track MP4 container (in the caller's work directory)."""
    transcode_seconds: float
    """Wall time spent preparing and verifying this track."""
    frame_pts_s: Float64[np.ndarray, "n"]
    """Source-track presentation time of each encoded frame, in seconds, in sample order."""


@dataclass(frozen=True, slots=True)
class MetadataPacket:
    """One demuxed timed-metadata packet."""

    pts_seconds: float
    """Packet PTS in MOV time."""
    items: list[bytes]
    """Metadata payloads after the QuickTime item header."""


def split_metadata_items(packet_data: bytes) -> list[bytes]:
    """Split concatenated mebx items, whose big-endian size includes the header."""
    items: list[bytes] = []
    position: int = 0
    while position + 8 <= len(packet_data):
        item_size: int = struct.unpack_from(">I", packet_data, position)[0]
        if item_size < 8 or position + item_size > len(packet_data):
            break
        items.append(packet_data[position + 8 : position + item_size])
        position += item_size
    return items


def demux_metadata(path: Path, stream_index: int) -> list[MetadataPacket]:
    """Demux all nonempty packets from one mebx stream."""
    return demux_metadata_streams(path, (stream_index,))[stream_index]


def demux_metadata_streams(path: Path, indices: tuple[int, ...]) -> dict[int, list[MetadataPacket]]:
    """Demux selected timed-metadata streams in one container pass."""
    packets: dict[int, list[MetadataPacket]] = {index: [] for index in indices}
    with av.open(str(path)) as container:
        streams: list[av.stream.Stream] = [container.streams[index] for index in indices]
        for packet in container.demux(*streams):
            payload: bytes = bytes(packet)
            if packet.pts is None or not payload:
                continue
            pts_seconds: float = float(packet.pts * packet.time_base)
            packets[packet.stream.index].append(MetadataPacket(pts_seconds, split_metadata_items(payload)))
    return packets


def track_packet_times(path: Path, stream_index: int) -> Float64[np.ndarray, "n"]:
    """Sorted presentation times in seconds for one source video track."""
    return np.asarray([float(timestamp) for timestamp in _packet_pts(path, stream_index)], dtype=np.float64)


def _packet_pts(path: Path, stream_index: int = 0) -> list[Fraction]:
    """Read the sorted presentation timestamps for all nonempty video packets."""
    timestamps: list[Fraction] = []
    with av.open(str(path)) as container:
        stream: av.stream.Stream = container.streams[stream_index]
        for packet in container.demux(stream):
            if packet.size != 0 and packet.pts is not None:
                timestamps.append(packet.pts * packet.time_base)
    return sorted(timestamps)


def _check_encoded_track(encoded_path: Path, num_source_frames: int) -> None:
    """Check that an encoded track can carry its source frames as a ``VideoStream``, one sample per frame.

    Rerun's ``Mp4Reader.info()`` reads the container only. The encode must be AV1 without reordered frames (a
    ``VideoStream`` cannot carry them, and the reader would silently re-encode) and hold one sample per source frame:
    ``-fps_mode passthrough`` neither drops nor duplicates, so sample ``i`` shows source frame ``i``. The encoder's own
    timestamps are not used: it rounds them onto its time base, up to half a frame off on the 60 fps wide track.
    """
    info = Mp4Reader(encoded_path).info()
    if info.codec != rr.VideoCodec.AV1:
        raise ValueError(f"transcode codec is {info.codec}, expected AV1")
    if info.has_b_frames:
        raise ValueError("transcode still contains reordered frames")
    if info.num_frames != num_source_frames:
        raise ValueError(f"transcode frame count changed: {num_source_frames} -> {info.num_frames}")


@dataclass(frozen=True, slots=True)
class DecodeChain:
    """ffmpeg decode options and filter graph that feed the AV1 encoder."""

    input_args: tuple[str, ...]
    """Options placed before ``-i``; empty for software decode."""
    video_filter: str
    """The ``-vf`` graph: optional leading-frame trim, rotation, then PTS rebase."""


CPU_ROTATIONS: dict[int, str] = {0: "", 1: "transpose=2,", 2: "hflip,vflip,", 3: "transpose=1,"}
CUDA_ROTATIONS: dict[int, str] = {0: "", 1: "transpose_cuda=dir=cclock,", 2: "transpose_cuda=dir=reversal,", 3: "transpose_cuda=dir=clock,"}
CUDA_INPUT_ARGS: tuple[str, ...] = ("-hwaccel", "cuda", "-hwaccel_output_format", "cuda")


def _trim_filter(drop_leading: int) -> str:
    """Drop leading frames post-decode in presentation order, so the encoder opens the kept range on a fresh keyframe."""
    return f"select='gte(n\\,{drop_leading})'," if drop_leading else ""


def cpu_decode_chain(quarter_turns: int, drop_leading: int) -> DecodeChain:
    """Software decode with CPU rotation; works with every encoder and ffmpeg build."""
    return DecodeChain((), _trim_filter(drop_leading) + CPU_ROTATIONS[quarter_turns % 4] + "setpts=PTS-STARTPTS")


def cuda_decode_chain(quarter_turns: int, drop_leading: int, cuda_filters: frozenset[str] | None) -> DecodeChain | None:
    """NVDEC decode with frames kept on the GPU for ``av1_nvenc``, or None when the build lacks a filter it needs.

    Args:
        quarter_turns: Counter-clockwise quarter turns baked into the output.
        drop_leading: Leading frames dropped after decode.
        cuda_filters: The build's ``*_cuda`` filter names, or None without the cuda hwaccel.
    """
    rotation: str = CUDA_ROTATIONS[quarter_turns % 4]
    if cuda_filters is None or (rotation and "transpose_cuda" not in cuda_filters):
        return None
    return DecodeChain(CUDA_INPUT_ARGS, _trim_filter(drop_leading) + rotation + "setpts=PTS-STARTPTS")


def parse_cuda_filters(hwaccels: str, filters: str) -> frozenset[str] | None:
    """The ``*_cuda`` filter names from ``ffmpeg -filters``, or None when ``ffmpeg -hwaccels`` has no cuda."""
    if "cuda" not in hwaccels.split():
        return None
    rows: list[list[str]] = [line.split() for line in filters.splitlines()]
    return frozenset(row[1] for row in rows if len(row) >= 3 and row[1].endswith("_cuda"))


@functools.cache
def ffmpeg_cuda_filters(ffmpeg_path: Path) -> frozenset[str] | None:
    """Probe one ffmpeg build for NVDEC decode and its ``*_cuda`` filters (conda-forge linux-aarch64 has none)."""
    hwaccels: str = subprocess.run([str(ffmpeg_path), "-hide_banner", "-hwaccels"], check=True, capture_output=True, text=True).stdout
    filters: str = subprocess.run([str(ffmpeg_path), "-hide_banner", "-filters"], check=True, capture_output=True, text=True).stdout
    return parse_cuda_filters(hwaccels, filters)


def prepare_video_track(path: Path, stream_index: int, output: Path, quarter_turns: int = 0, drop_leading: int = 0) -> VideoSamples:
    """Transcode one video track to AV1 at ``output``, baking the rotation and dropping leading frames; also return each frame's source time.

    NVDEC + ``transpose_cuda`` gives av1_nvenc the same pixels as the CPU chain (byte-identical AV1 on a real MOV), so a
    failed GPU decode retries on the CPU; an NVENC session clash retries the same command (``video_encoding.run_nvenc``).
    """
    started: float = time.perf_counter()
    all_pts: list[Fraction] = _packet_pts(path, stream_index)
    # The MOV edit list hides negative-PTS pre-roll samples from the decoder, so ``drop_leading`` (counted over all
    # packets) covers them first; the select filter counts decoded frames and drops only the rest.
    hidden: int = sum(1 for pts in all_pts if pts < 0)
    first_kept: int = max(drop_leading, hidden)
    decoded_drop: int = first_kept - hidden
    source_pts: list[Fraction] = all_pts[first_kept:]
    if not source_pts:
        raise ValueError(f"dropping {drop_leading} leading frames leaves track {stream_index} empty")
    frame_pts_s: Float64[np.ndarray, "n"] = np.asarray([float(pts) for pts in source_pts], dtype=np.float64)
    ffmpeg_path: Path = resolve_ffmpeg()
    require_av1_nvenc(ffmpeg_path)
    cuda_chain: DecodeChain | None = cuda_decode_chain(quarter_turns, decoded_drop, ffmpeg_cuda_filters(ffmpeg_path))
    chains: list[DecodeChain] = [*([cuda_chain] if cuda_chain is not None else []), cpu_decode_chain(quarter_turns, decoded_drop)]
    errors: list[str] = []
    for chain in chains:
        command: list[str] = [
            str(ffmpeg_path), "-y", "-v", "warning", "-copyts", "-noautorotate", *chain.input_args, "-i", str(path),
            "-map", f"0:{stream_index}", "-an", "-vf", chain.video_filter, *AV1_SETTINGS, "-fps_mode", "passthrough", str(output),
        ]  # fmt: skip
        result: subprocess.CompletedProcess[str] = run_nvenc(lambda fds, command=command: subprocess.run(command, pass_fds=fds, check=False, capture_output=True, text=True))
        if result.returncode == 0:
            _check_encoded_track(output, len(source_pts))
            return VideoSamples(output, time.perf_counter() - started, frame_pts_s)
        errors.append(result.stderr[-2000:])
        if nvenc_session_failure(result.stderr):
            break
    raise RuntimeError(f"every AV1 transcode attempt of {path.name} track {stream_index} failed:\n" + "\n".join(errors))
