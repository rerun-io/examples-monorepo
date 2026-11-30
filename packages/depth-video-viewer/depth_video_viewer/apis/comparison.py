"""Comparison recording: one depth layer as raw `DepthImage`, PNG `EncodedDepthImage` and `DepthVideoStream`, with an error map.

Reads a published layer that holds millimetre PNG depth under a pinhole (e.g. Gen-HumanEgo `depth_pinhole`), copies
it into the output, and adds beside the depth entity:

- `depth_raw_mm`: the decoded millimetres, uncompressed uint16, a stock `DepthImage` (the reference);
- `depth_video`: the depth as 10-bit codes (log by default, or linear) in AV1 Main 10-bit monochrome lossless, logged
  with `log_depth_video`;
- the control the viewer must draw pixel-identical to the video: for log codes `depth_decoded_m`, the float64 reference
  decode of the codes as `F32` metres; for linear codes `depth_codes_png`, the codes as 16-bit PNGs;
- `error_video_mm`: per-pixel |video - raw| in mm, and `/errors/video/{max,p99}` per frame.

The PNG layer is lossless, so its error is zero by construction and only its view name says so. The default blueprint
shows raw / PNG / video in 2D and as 3D clouds from one eye, then the video error map and plot; view names carry the
bytes per frame and the largest error.
"""

import io
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Float32, Float64, Int64, UInt16
from numpy import ndarray
from PIL import Image

from depth_video_viewer.encode import NVENC_GUARD, Libaom, LinearCodes, LogCodes, Nvenc, decode_av1, encode_av1, to_codes, to_log_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

RAW = "depth_raw_mm"
VIDEO = "depth_video"
BOUNDS = "image_bounds"
CODES_PNG = "depth_codes_png"
DECODED_M = "depth_decoded_m"
ERROR = "error_video_mm"
EYE = rrb.EyeControls3D(position=[0.0, -0.25, -0.35], look_target=[0.0, 0.0, 0.45], eye_up=[0.0, -1.0, 0.0])


@dataclass(frozen=True, slots=True)
class Config:
    source: Path
    """Layer .rrd with an `EncodedDepthImage` of millimetre PNGs."""
    output: Path
    """Where to write the comparison recording."""
    depth_entity: str = "/world/rig_00/cam_07/pinhole/depth"
    frames: int | None = None
    """Keep only the first N frames (default: all)."""
    gop: int = 10
    codes: Literal["log", "linear"] = "log"
    """Log codes (`LogCodes`, the default) or linear codes with a unit per clip (`to_codes`)."""
    log: LogCodes = field(default_factory=LogCodes)
    """The log parameters, for `codes` "log"."""
    encoder: Literal["libaom", "nvenc"] = "libaom"
    """libaom (lossless, the default) or `av1_nvenc` (lossy; log codes then get at least the `NVENC_GUARD` guard)."""
    qp: int = 1
    """The NVENC constant QP."""
    range_mm: float = 2000.0
    """Visible depth range, the same for every depth entity."""
    error_range_mm: float = 5.0
    """Colormap range of the error map; 0 is black."""
    point_fill_ratio: float = 0.35
    timeline: str = "video_time"


@dataclass(frozen=True, slots=True)
class Variant:
    """One way of storing the depth, as one 2D and one 3D view."""

    entity: str
    """Child of the pinhole entity."""
    label: str
    kb_per_frame: float
    error: str
    """What the view name says about the error against raw."""


def read_depth_pngs(chunks: list[rrc.Chunk], entity: str, timeline: str) -> tuple[Int64[ndarray, "n"], list[bytes]]:
    """Times (ns) and PNG blobs of an `EncodedDepthImage` entity, in time order."""
    blob_column = rr.EncodedDepthImage.descriptor_blob().component
    times: list[int] = []
    blobs: list[bytes] = []
    for chunk in chunks:
        if str(chunk.entity_path) != entity:
            continue
        batch = chunk.to_record_batch()
        if blob_column not in batch.schema.names:
            continue
        column = batch.column(blob_column)
        if not (column.value_lengths().to_numpy(zero_copy_only=False) == 1).all():
            raise ValueError(f"{entity}: every row must hold one blob (a clear or a multi-blob row would misalign the frames)")
        times += batch.column(timeline).cast("int64").to_pylist()
        # list<blob> with one blob per row; slice the bytes by their offsets instead of making a Python int per byte.
        rows = column.flatten()
        data = rows.values.to_numpy(zero_copy_only=True)
        offsets = rows.offsets.to_numpy()
        blobs += [data[start:end].tobytes() for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
    order = np.argsort(np.asarray(times, np.int64), kind="stable")
    return np.asarray(times, np.int64)[order], [blobs[i] for i in order]


def source_chunks(chunks: list[rrc.Chunk], timeline: str, end_ns: int | None) -> Iterator[rrc.Chunk]:
    """The source chunks; with `end_ns`, temporal rows after it on `timeline` are dropped (static data stays)."""
    for chunk in chunks:
        if end_ns is None or chunk.is_static:
            yield chunk
            continue
        batch = chunk.to_record_batch()
        if timeline not in batch.schema.names:
            yield chunk
            continue
        kept = batch.filter(batch.column(timeline).cast("int64").to_numpy() <= end_ns)
        if kept.num_rows:
            yield from rrc.Chunk.from_record_batch(kept)


def png_u16(codes: UInt16[ndarray, "h w"]) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(codes).save(buf, format="PNG")
    return buf.getvalue()


def main(config: Config) -> None:
    chunks = list(rrc.RrdReader(config.source).store().stream())
    times, pngs = read_depth_pngs(chunks, config.depth_entity, config.timeline)
    if config.frames is not None and config.frames < 1:
        raise ValueError(f"frames must be positive, got {config.frames}")
    if config.frames is not None and config.frames < len(times):
        # Through the last kept time, ties included: the copied source layer ends at the same time.
        kept = int(np.searchsorted(times, times[config.frames - 1], side="right"))
        times, pngs = times[:kept], pngs[:kept]
    if not pngs:
        raise ValueError(f"no EncodedDepthImage blobs at {config.depth_entity} in {config.source}")
    depth_mm = np.stack([np.asarray(Image.open(io.BytesIO(p)), np.uint16) for p in pngs])
    code_map: LinearCodes | LogCodes
    if config.codes == "log":
        log = replace(config.log, guard=max(config.log.guard, NVENC_GUARD)) if config.encoder == "nvenc" else config.log
        codes, code_map = to_log_codes(depth_mm / 1000.0, log), log
    else:
        codes, unit_mm = to_codes(depth_mm)
        code_map = LinearCodes(1000.0 / unit_mm)
    encoder = Nvenc(qp=config.qp) if config.encoder == "nvenc" else Libaom()
    samples = encode_av1(codes, gop=config.gop, encoder=encoder)
    decoded = decode_av1(samples, *codes.shape[1:])
    changed = float(np.mean(decoded != codes))
    if encoder.exact and changed:
        raise RuntimeError("AV1 lossless round trip changed a code")

    pinhole, depth_name = config.depth_entity.rsplit("/", 1)
    n, h, w = codes.shape
    rec = rr.RecordingStream("depth_video_viewer_comparison")
    rec.save(config.output)
    rec.send_chunks(source_chunks(chunks, config.timeline, int(times[-1]) if config.frames is not None else None))
    index = [rr.TimeColumn(config.timeline, duration=times.astype("timedelta64[ns]"))]
    f32 = rr.components.ImageFormat(width=w, height=h, channel_datatype="F32")
    # The error from decoded values, as ffmpeg decodes the video: lossless AV1 decoding is bit-exact across conforming
    # decoders, and the viewer's rav1d path is tested to return the same codes. Each mapping also logs the control the
    # viewer must draw pixel-identical to the video.
    if isinstance(code_map, LogCodes):
        decoded_m: Float64[ndarray, "n h w"] = code_map.to_metres(decoded)
        decoded_mm: Float32[ndarray, "n h w"] = (decoded_m * 1000.0).astype(np.float32)
        mapping = f"log {code_map.depth_min:g}-{code_map.depth_max:g} m, shift {code_map.shift:g} m"
        display_range = (0.0, config.range_mm / 1000.0)
        rr.log(f"{pinhole}/{DECODED_M}", rr.DepthImage.from_fields(format=f32, meter=1.0, depth_range=display_range, colormap="turbo",
                                                                   point_fill_ratio=config.point_fill_ratio), static=True, recording=rec)  # fmt: skip
        buffers = [d.astype(np.float32).tobytes() for d in decoded_m]
        rr.send_columns(f"{pinhole}/{DECODED_M}", indexes=index, columns=rr.DepthImage.columns(buffer=buffers), recording=rec)
    else:
        meter = code_map.meter
        # The codes the viewer draws: decoded, with the guard codes as no depth.
        shown_codes: UInt16[ndarray, "n h w"] = np.where(decoded > code_map.guard, decoded, 0).astype(np.uint16)
        decoded_mm = shown_codes.astype(np.float32) * np.float32(1000.0 / meter)
        mapping = f"linear, unit {1000.0 / meter:.4f} mm"
        display_range = (0.0, config.range_mm * meter / 1000.0)
        rr.log(f"{pinhole}/{CODES_PNG}", rr.EncodedDepthImage.from_fields(media_type="image/png", meter=meter, depth_range=display_range, colormap="turbo",
                                                                          point_fill_ratio=config.point_fill_ratio), static=True, recording=rec)  # fmt: skip
        rr.send_columns(
            f"{pinhole}/{CODES_PNG}", indexes=index, columns=rr.EncodedDepthImage.columns(blob=[png_u16(c) for c in shown_codes]), recording=rec
        )
    error = np.abs(decoded_mm - depth_mm)
    error_max = error.reshape(n, -1).max(axis=1)
    error_p99 = np.array([np.percentile(e[d > 0], 99) if (d > 0).any() else 0.0 for e, d in zip(error, depth_mm, strict=True)])
    variants = [
        Variant(RAW, "Raw uint16 mm (DepthImage)", depth_mm[0].nbytes / 1e3, "reference"),
        Variant(depth_name, "PNG mm (EncodedDepthImage)", sum(map(len, pngs)) / n / 1e3, "max err 0 (lossless)"),
        Variant(
            VIDEO,
            f"AV1 10-bit {config.codes}, {config.encoder} (DepthVideoStream)",
            sum(map(len, samples)) / n / 1e3,
            f"max err {error_max.max():.2f} mm",
        ),
    ]
    props = DepthVideoProperties(code_map, encoder, rr.components.Colormap.Turbo, display_range, config.point_fill_ratio)
    log_depth_video(f"{pinhole}/{VIDEO}", samples, times, props, timeline=config.timeline, recording=rec)
    u16 = rr.components.ImageFormat(width=w, height=h, channel_datatype="U16")
    rr.log(f"{pinhole}/{RAW}", rr.DepthImage.from_fields(format=u16, meter=1000.0, depth_range=(0.0, config.range_mm), colormap="turbo",
                                                                point_fill_ratio=config.point_fill_ratio), static=True, recording=rec)  # fmt: skip
    rr.send_columns(f"{pinhole}/{RAW}", indexes=index, columns=rr.DepthImage.columns(buffer=[d.tobytes() for d in depth_mm]), recording=rec)
    # The published millimetre layer gets the same style, so every depth entity compares 1:1.
    rr.log(config.depth_entity, rr.EncodedDepthImage.from_fields(depth_range=(0.0, config.range_mm), colormap="turbo", point_fill_ratio=config.point_fill_ratio),
           static=True, recording=rec)  # fmt: skip

    rr.log(f"{pinhole}/{ERROR}", rr.DepthImage.from_fields(format=f32, meter=1000.0, colormap="inferno", depth_range=(0.0, config.error_range_mm)),
           static=True, recording=rec)  # fmt: skip
    rr.send_columns(f"{pinhole}/{ERROR}", indexes=index, columns=rr.DepthImage.columns(buffer=[e.tobytes() for e in error]), recording=rec)
    for stat, values in (("max", error_max), ("p99", error_p99)):
        rr.send_columns(f"/errors/video/{stat}", indexes=index, columns=rr.Scalars.columns(scalars=values), recording=rec)

    # A transparent box over the image gives the 2D views bounds: the out-of-tree visualizer cannot add them, and a view
    # with no bounds draws "No data available." over the video.
    rr.log(f"{pinhole}/{BOUNDS}", rr.Boxes2D(mins=[0, 0], sizes=[w, h], colors=[[0, 0, 0, 0]]), static=True, recording=rec)
    rec.send_blueprint(three_way_blueprint(pinhole, (w, h), variants, float(error_max.max()), config.error_range_mm))
    rec.flush()
    sizes = ", ".join(f"{v.entity} {v.kb_per_frame:.1f}" for v in variants)
    print(f"{n} frames {w}x{h}, {mapping}, {encoder.describe()}: {100 * changed:.2f} % of codes changed, kB/frame: {sizes}; video error max {error_max.max():.3f} mm, "
          f"p99 max {error_p99.max():.3f} mm -> {config.output}")  # fmt: skip


def three_way_blueprint(pinhole: str, size: tuple[int, int], variants: list[Variant], error_max: float, error_range_mm: float) -> rrb.Blueprint:
    """The variants in 2D, the same as 3D clouds from one eye, then the video error map and the error plot."""
    camera = pinhole.rsplit("/", 1)[0]
    bounds = rrb.VisualBounds2D(x_range=[0.0, size[0]], y_range=[0.0, size[1]])
    not_in_3d = [v.entity for v in variants] + [CODES_PNG, DECODED_M, ERROR, BOUNDS]
    views_2d, views_3d = [], []
    for v in variants:
        name = f"{v.label}: {v.kb_per_frame:.1f} kB/frame, {v.error}"
        views_2d.append(rrb.Spatial2DView(name=name, origin=pinhole, contents=[f"$origin/{BOUNDS}", f"$origin/{v.entity}"], visual_bounds=bounds))
        hidden = [f"- {pinhole}/{other}" for other in not_in_3d if other != v.entity]
        views_3d.append(rrb.Spatial3DView(name=name, origin=camera, contents=["$origin/**", *hidden], eye_controls=EYE, background=[20, 20, 24]))
    error_map = rrb.Spatial2DView(name=f"|video - raw| mm, 0-{error_range_mm:g} mm inferno: max {error_max:.2f} mm", origin=pinhole,
                                  contents=[f"$origin/{BOUNDS}", f"$origin/{ERROR}"], visual_bounds=bounds)  # fmt: skip
    plot = rrb.TimeSeriesView(name="Video error per frame (mm): max and p99", origin="/errors")
    return rrb.Blueprint(rrb.Vertical(rrb.Horizontal(*views_2d), rrb.Horizontal(*views_3d), rrb.Horizontal(error_map, plot)), collapse_panels=True)
