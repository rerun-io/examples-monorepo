"""MOV track remuxing and QuickTime timed-metadata framing."""

import functools
import hashlib
import os
import shutil
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import rerun as rr
from jaxtyping import Float64
from rerun.chunk import Chunk, ChunkStore, LazyChunkStream, OptimizationProfile
from rerun.experimental import Mp4Reader
from simplecv.catalog_layers import atomic_write

from arkitscenes_download.ingest.paths import TIMELINE

TRANSCODE_DIR: Path = Path("/tmp/arkit_spike")
SAMPLE_COLUMN: str = rr.VideoStream.descriptor_sample().component
KEYFRAME_COLUMN: str = rr.VideoStream.descriptor_is_keyframe().component


@dataclass(frozen=True, slots=True)
class VideoSamples:
    """One prepared single-track MP4 video asset."""

    path: Path
    """Path to a prepared single-track MP4 container."""
    delete_after_use: bool
    """Whether the consumer must remove the prepared file."""
    encoder: str
    """Encoder or remux mode used to prepare the track."""
    settings: str
    """Exact encoder settings used for provenance and cache identity."""
    ffmpeg_version: str
    """Preparing ffmpeg version."""
    transcode_seconds: float
    """Wall time spent preparing and verifying this track."""
    frame_pts_s: Float64[np.ndarray, "n"]
    """Source-track presentation time of each encoded frame, in seconds, in sample order."""


def resolve_ffmpeg() -> Path:
    """Resolve ffmpeg from an explicit override or the active environment."""
    configured: str | None = os.environ.get("FFMPEG_PATH")
    executable: str | None = configured or shutil.which("ffmpeg")
    if executable is None:
        raise FileNotFoundError("ffmpeg is required; run in the Pixi viz environment or set FFMPEG_PATH")
    return Path(executable)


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


def _transcode_av1(
    path: Path, stream_index: int, quarter_turns: int = 0, drop_leading: int = 0
) -> tuple[Path, str, str, str, Float64[np.ndarray, "n"]]:
    """Transcode one video track to calibrated AV1 settings, dropping leading frames; also return each frame's source time."""
    TRANSCODE_DIR.mkdir(parents=True, exist_ok=True)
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
    # p4: on 47670311's wide track p4/p5/p7 scored the same SSIM (0.95589) and PSNR (28.4995 dB) at ~100 MB; p4 encodes 42% faster.
    nvenc: list[str] = ["-c:v", "av1_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "30"]
    svt: list[str] = ["-c:v", "libsvtav1", "-preset", "6", "-crf", "32"]
    ffmpeg_path: Path = resolve_ffmpeg()
    version: str = subprocess.run([str(ffmpeg_path), "-version"], check=True, capture_output=True, text=True).stdout.splitlines()[0]
    stat = path.stat()
    errors: list[str] = []
    cpu_chain: DecodeChain = cpu_decode_chain(quarter_turns, decoded_drop)
    cuda_chain: DecodeChain | None = cuda_decode_chain(quarter_turns, decoded_drop, ffmpeg_cuda_filters(ffmpeg_path))
    # NVDEC + transpose_cuda gives av1_nvenc the same pixels as the CPU chain
    # (byte-identical AV1 on a real MOV), so the decode path is not part of the
    # settings or cache identity. Any failure on the GPU chain retries on the CPU.
    attempts: list[tuple[str, list[str], DecodeChain]] = [("av1_nvenc", nvenc, cuda_chain)] if cuda_chain is not None else []
    attempts += [("av1_nvenc", nvenc, cpu_chain), ("svt_av1", svt, cpu_chain)]
    for encoder_name, encoder, chain in attempts:
        settings: str = " ".join(encoder)
        identity: str = f"{stat.st_size}:{stat.st_mtime_ns}:{stream_index}:{quarter_turns % 4}:{decoded_drop}:{settings}"
        fingerprint: str = hashlib.sha256(identity.encode()).hexdigest()[:16]
        output_path: Path = TRANSCODE_DIR / f"{path.stem}_track_{stream_index}_rot{quarter_turns % 4}_{fingerprint}.mp4"
        if output_path.exists():
            try:
                _check_encoded_track(output_path, len(source_pts))
                return output_path, encoder_name, settings, version, frame_pts_s
            except (ValueError, RuntimeError):
                output_path.unlink()
        with tempfile.NamedTemporaryFile(prefix=f"{output_path.stem}_encoded_", suffix=".mp4", dir=TRANSCODE_DIR, delete=False) as encoded_file:
            encoded_path: Path = Path(encoded_file.name)
        command: list[str] = [
            str(ffmpeg_path),
            "-y",
            "-v",
            "warning",
            "-copyts",
            "-noautorotate",
            *chain.input_args,
            "-i",
            str(path),
            "-map",
            f"0:{stream_index}",
            "-an",
            "-vf",
            chain.video_filter,
            *encoder,
            "-fps_mode",
            "passthrough",
            str(encoded_path),
        ]
        try:
            try:
                result: subprocess.CompletedProcess[str] = subprocess.run(command, check=False, capture_output=True, text=True)
            except FileNotFoundError as error:
                errors.append(str(error))
                continue
            if result.returncode == 0:
                _check_encoded_track(encoded_path, len(source_pts))
                encoded_path.replace(output_path)
                return output_path, encoder_name, settings, version, frame_pts_s
            errors.append(result.stderr[-2000:])
        finally:
            encoded_path.unlink(missing_ok=True)
    raise RuntimeError("every AV1 transcode attempt failed:\n" + "\n".join(errors))


def prepare_video_track(
    path: Path, stream_index: int, quarter_turns: int = 0, keep_transcode_cache: bool = False, drop_leading: int = 0
) -> VideoSamples:
    """Prepare one track by always transcoding it to AV1."""
    started: float = time.perf_counter()
    transcode_path, encoder, settings, version, frame_pts_s = _transcode_av1(path, stream_index, quarter_turns, drop_leading)
    elapsed: float = time.perf_counter() - started
    return VideoSamples(transcode_path, not keep_transcode_cache, encoder, settings, version, elapsed, frame_pts_s)


def write_video_layer(output_path: Path, recording_id: str, entity_path: str, video: VideoSamples, frame_times_s: Float64[np.ndarray, "n"], epoch: float) -> None:
    """Write one video layer: Rerun's Mp4Reader reads the encoded track, a retag moves each sample onto the capture clock.

    Sample ``i`` (the reader emits them in presentation order) goes to ``frame_times_s[i] - epoch``, converted to
    nanoseconds exactly as ``send_columns`` converts the other layers' times. The reader's sparse keyframe marker
    follows the sample it marks. The layer is written ``OBJECT_STORE``-optimized and replaces ``output_path`` atomically.
    dataforge's ``log_video_stream(times_ns=...)`` does the same retag for a RecordingStream; a shared cursor is open work.
    """
    capture_ns: pa.Array = rr.TimeColumn(TIMELINE, duration=frame_times_s - epoch).as_arrow_array()
    cursor: int = 0
    capture_by_pts: dict[int, int] = {}

    def retag(chunk: Chunk) -> Chunk:
        nonlocal cursor
        if chunk.is_static:  # the codec chunk carries no timeline
            return chunk
        batch: pa.RecordBatch = chunk.to_record_batch()
        index: int = batch.schema.get_field_index(TIMELINE)
        pts: list[int] = batch.column(index).cast(pa.int64()).to_pylist()
        if SAMPLE_COLUMN in batch.schema.names:
            if cursor + chunk.num_rows > len(capture_ns):
                raise ValueError(f"{video.path.name} has more samples than its {len(capture_ns)} capture times")
            times: pa.Array = capture_ns.slice(cursor, chunk.num_rows)
            capture_by_pts.update(zip(pts, times.cast(pa.int64()).to_pylist(), strict=True))
            cursor += chunk.num_rows
        elif KEYFRAME_COLUMN in batch.schema.names:  # the keyframe marker, emitted after every sample chunk
            times = pa.array([capture_by_pts[value] for value in pts], type=pa.int64())
        else:
            raise ValueError(f"{video.path.name}: unexpected Mp4Reader chunk with columns {batch.schema.names}")
        field: pa.Field = batch.schema.field(index)  # keeps rerun:kind=index; a field without it turns the chunk static
        return Chunk.from_record_batch(batch.set_column(index, field, times.cast(field.type)))[0]

    samples: LazyChunkStream = Mp4Reader(video.path, entity_path=entity_path, timeline_name=TIMELINE).stream().map(retag)
    provenance: Chunk = Chunk.from_columns(
        entity_path,
        indexes=[],
        columns=rr.AnyValues.columns(encoder=[video.encoder], encoder_settings=[video.settings], ffmpeg_version=[video.ffmpeg_version]),
    )
    store: ChunkStore = LazyChunkStream.merge(samples, LazyChunkStream.from_iter([provenance])).collect(optimize=OptimizationProfile.OBJECT_STORE)
    if cursor != len(capture_ns) or len(capture_by_pts) != cursor:
        raise ValueError(f"{video.path.name} has {cursor} samples ({len(capture_by_pts)} distinct PTS) for {len(capture_ns)} capture times")
    with atomic_write(output_path) as temp_path:
        store.write_rrd(temp_path, application_id="arkitscenes", recording_id=recording_id)
