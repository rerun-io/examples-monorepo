"""Repack a live growing SOG `.rrd` with AV1 `VideoStream` RGB and 10-bit AV1 `DepthVideoStream`."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Int64, UInt8, UInt16
from numpy import ndarray


@dataclass(frozen=True, slots=True)
class CompactRrdStats:
    """Exact size and quality summary for a compacted live Rerun recording."""

    source_bytes: int
    """Input `.rrd` file size in bytes."""
    output_bytes: int
    """Optimized output `.rrd` file size in bytes."""
    frames: int
    """Number of synchronized camera/depth frames encoded."""
    raw_rgb_bytes: int
    """Uncompressed RGB24 bytes across all encoded frames."""
    av1_rgb_bytes: int
    """Encoded AV1 IVF `VideoStream` bytes across all RGB frames."""
    raw_depth_bytes: int
    """Uncompressed uint16 depth bytes across all encoded frames."""
    av1_depth_bytes: int
    """Encoded 10-bit monochrome AV1 `DepthVideoStream` bytes."""
    depth_unit_mm: float
    """Linear quantization step in millimetres for 10-bit depth codes."""
    depth_max_error_mm: float
    """Maximum absolute depth error (mm) after lossless 10-bit AV1 round-trip."""


def _encode_rgb_av1_ivf(
    rgb_stack: UInt8[ndarray, "n h w 3"],
    *,
    fps: int = 15,
    crf: int = 26,
    gop: int = 10,
    threads: int = 8,
) -> list[bytes]:
    """Encode an RGB24 stack to raw AV1 IVF temporal units for `rr.VideoStream`."""
    from depth_video_viewer.encode import split_ivf

    n: int = int(rgb_stack.shape[0])
    h: int = int(rgb_stack.shape[1])
    w: int = int(rgb_stack.shape[2])
    cmd: list[str] = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libaom-av1",
        "-usage",
        "realtime",
        "-cpu-used",
        "8",
        "-row-mt",
        "1",
        "-threads",
        str(threads),
        "-crf",
        str(crf),
        "-b:v",
        "0",
        "-g",
        str(gop),
        "-keyint_min",
        str(gop),
        "-pix_fmt",
        "yuv420p",
        "-f",
        "ivf",
        "-",
    ]
    ivf: bytes = subprocess.check_output(cmd, input=rgb_stack.tobytes())
    samples: list[bytes] = split_ivf(ivf)
    if len(samples) != n:
        raise RuntimeError(f"AV1 encoder returned {len(samples)} samples for {n} RGB frames")
    return samples


def _with_video_time(chunk: rrc.Chunk, fps: int) -> list[rrc.Chunk]:
    """Attach a duration `video_time` timeline derived from `frame` sequence numbers."""
    rb: pa.RecordBatch = chunk.to_record_batch()
    if chunk.is_static or "frame" not in rb.schema.names:
        return [chunk]
    frame_np: Int64[ndarray, "m"] = rb.column("frame").to_numpy(zero_copy_only=False).astype(np.int64)
    vt_ns: Int64[ndarray, "m"] = (frame_np * (1_000_000_000 // fps)).astype(np.int64)
    field: pa.Field = pa.field("video_time", pa.duration("ns"), nullable=False, metadata={b"rerun:kind": b"time"})
    idx: int = rb.schema.get_field_index("frame") + 1
    new_fields: list[pa.Field] = list(rb.schema)
    new_cols: list[pa.Array] = list(rb.columns)
    new_fields.insert(idx, field)
    new_cols.insert(idx, pa.array(vt_ns, type=pa.duration("ns")))
    new_rb: pa.RecordBatch = pa.RecordBatch.from_arrays(new_cols, schema=pa.schema(new_fields, metadata=rb.schema.metadata))
    return list(rrc.Chunk.from_record_batch(new_rb))


def compact_live_rrd(
    source: Path,
    output: Path,
    *,
    fps: int = 15,
    rgb_crf: int = 26,
    gop: int = 10,
    threads: int = 8,
    rerun_bin: str = "rerun-canonical",
) -> CompactRrdStats:
    """Replace raw RGB/depth frames with AV1 `VideoStream` + 10-bit AV1 `DepthVideoStream`."""
    from depth_video_viewer.encode import LinearCodes, decode_av1, encode_av1, to_codes
    from depth_video_viewer.log import DepthVideoProperties, log_depth_video

    chunks: list[rrc.Chunk] = list(rrc.RrdReader(source).store().stream())
    rgb_frames: list[tuple[int, UInt8[ndarray, "h w 3"]]] = []
    depth_frames: list[tuple[int, UInt16[ndarray, "h w"]]] = []
    other_chunks: list[rrc.Chunk] = []

    for chunk in chunks:
        ent: str = chunk.entity_path
        rb: pa.RecordBatch = chunk.to_record_batch()
        cols: set[str] = set(rb.schema.names)
        if ent == "/world/camera/rgb" and "Image:buffer" in cols:
            for f_id, buf, fmt in zip(
                rb.column("frame").to_pylist(),
                rb.column("Image:buffer").to_pylist(),
                rb.column("Image:format").to_pylist(),
                strict=True,
            ):
                arr_rgb: UInt8[ndarray, "h w 3"] = np.asarray(buf[0], dtype=np.uint8).reshape(fmt[0]["height"], fmt[0]["width"], 3)
                rgb_frames.append((int(f_id), arr_rgb))
            continue
        if ent == "/world/camera/stereo/depth" and "DepthImage:buffer" in cols:
            for f_id, buf, fmt in zip(
                rb.column("frame").to_pylist(),
                rb.column("DepthImage:buffer").to_pylist(),
                rb.column("DepthImage:format").to_pylist(),
                strict=True,
            ):
                arr_d: UInt16[ndarray, "h w"] = np.frombuffer(bytes(buf[0]), dtype=np.uint16).reshape(fmt[0]["height"], fmt[0]["width"])
                depth_frames.append((int(f_id), arr_d))
            continue
        other_chunks.append(chunk)

    if not rgb_frames or not depth_frames:
        raise ValueError(f"{source}: missing raw RGB or DepthImage frames")
    rgb_frames.sort(key=lambda item: item[0])
    depth_frames.sort(key=lambda item: item[0])

    rgb_stack: UInt8[ndarray, "n h w 3"] = np.stack([a for _, a in rgb_frames])
    depth_stack: UInt16[ndarray, "n h w"] = np.stack([a for _, a in depth_frames])
    h: int = int(depth_stack.shape[1])
    w: int = int(depth_stack.shape[2])

    rgb_samples: list[bytes] = _encode_rgb_av1_ivf(rgb_stack, fps=fps, crf=rgb_crf, gop=gop, threads=threads)
    codes: UInt16[ndarray, "n h w"]
    unit_mm: float
    codes, unit_mm = to_codes(depth_stack)
    depth_samples: list[bytes] = encode_av1(codes, gop=gop, threads=threads, crf=None)
    decoded: UInt16[ndarray, "n h w"] = decode_av1(depth_samples, h, w)
    if not np.array_equal(decoded, codes):
        raise RuntimeError("Lossless 10-bit AV1 depth round-trip changed a code")
    max_err_mm: float = float(np.abs(decoded.astype(np.float32) * np.float32(unit_mm) - depth_stack).max())

    rgb_times_ns: Int64[ndarray, "n"] = np.array([f * (1_000_000_000 // fps) for f, _ in rgb_frames], dtype=np.int64)
    depth_times_ns: Int64[ndarray, "n"] = np.array([f * (1_000_000_000 // fps) for f, _ in depth_frames], dtype=np.int64)

    with tempfile.NamedTemporaryFile(suffix=".rrd", delete=False) as tmp:
        unopt_path: Path = Path(tmp.name)

    try:
        rec: rr.RecordingStream = rr.RecordingStream("k1-splat")
        rec.save(unopt_path)
        for chunk in other_chunks:
            rec.send_chunks(_with_video_time(chunk, fps))

        rr.log("/world/camera/rgb", rr.VideoStream(codec=rr.VideoCodec.AV1), static=True, recording=rec)
        rr.send_columns(
            "/world/camera/rgb",
            indexes=[
                rr.TimeColumn("video_time", duration=rgb_times_ns.astype("timedelta64[ns]")),
                rr.TimeColumn("frame", sequence=np.array([f for f, _ in rgb_frames], dtype=np.int64)),
            ],
            columns=rr.VideoStream.columns(sample=rgb_samples),
            recording=rec,
        )

        props: DepthVideoProperties = DepthVideoProperties(
            codes=LinearCodes(1000.0 / unit_mm),
            colormap=rr.components.Colormap.Turbo,
            depth_range=(0.0, float(codes.max())),
            point_fill_ratio=0.35,
            codec=rr.components.VideoCodec.AV1,
        )
        log_depth_video("/world/camera/stereo/depth", depth_samples, depth_times_ns, props, timeline="video_time", recording=rec)

        bp: rrb.Blueprint = rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(
                    name="Live Growing SogSplats3D Map",
                    origin="/world",
                    contents=["$origin/**", "- $origin/camera/stereo/depth"],
                ),
                rrb.Vertical(
                    rrb.Spatial2DView(name="K1 Camera (AV1 VideoStream)", origin="/world/camera/rgb"),
                    rrb.Spatial2DView(name="LAS2 Depth (10-bit AV1 DepthVideoStream)", origin="/world/camera/stereo/depth"),
                    rrb.TimeSeriesView(name="Training", origin="/training"),
                ),
                column_shares=[2.0, 1.0],
            ),
            rrb.TimePanel(timeline="video_time", state="collapsed"),
            collapse_panels=True,
        )
        rec.send_blueprint(bp)
        rec.flush()

        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([rerun_bin, "rrd", "optimize", "--output", str(output), str(unopt_path)])
    finally:
        unopt_path.unlink(missing_ok=True)

    return CompactRrdStats(
        source_bytes=source.stat().st_size,
        output_bytes=output.stat().st_size,
        frames=len(rgb_frames),
        raw_rgb_bytes=rgb_stack.nbytes,
        av1_rgb_bytes=sum(len(s) for s in rgb_samples),
        raw_depth_bytes=depth_stack.nbytes,
        av1_depth_bytes=sum(len(s) for s in depth_samples),
        depth_unit_mm=unit_mm,
        depth_max_error_mm=max_err_mm,
    )
