"""Comparison recording: raw `DepthImage`, PNG `EncodedDepthImage`, `DepthVideoStream` and an error map."""

import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
import rerun.chunk as rrc
from jaxtyping import Int64, UInt16
from numpy import ndarray
from PIL import Image

from depth_video_viewer.encode import LinearCodes, decode_av1, encode_av1, require, to_codes
from depth_video_viewer.log import DepthVideoProperties, log_depth_video

RAW, VIDEO, CODES_PNG, ERROR = "depth_raw_mm", "depth_video", "depth_codes_png", "error_video_mm"
EYE = rrb.EyeControls3D(position=[0.0, -0.25, -0.35], look_target=[0.0, 0.0, 0.45], eye_up=[0.0, -1.0, 0.0])


@dataclass(frozen=True, slots=True)
class Config:
    source: Path
    output: Path
    depth_entity: str = "/world/rig_00/cam_07/pinhole/depth"
    frames: int | None = None
    gop: int = 10
    range_mm: float = 2000.0
    error_range_mm: float = 5.0
    point_fill_ratio: float = 0.35
    timeline: str = "video_time"


def read_depth_pngs(chunks: list[rrc.Chunk], entity: str, timeline: str) -> tuple[Int64[ndarray, "n"], list[bytes]]:
    blob_col, times, blobs = rr.EncodedDepthImage.descriptor_blob().component, [], []
    for chunk in chunks:
        if str(chunk.entity_path) != entity or blob_col not in (batch := chunk.to_record_batch()).schema.names:
            continue
        require((batch.column(blob_col).value_lengths().to_numpy(zero_copy_only=False) == 1).all(), f"{entity}: every row must hold one blob")
        times += batch.column(timeline).cast("int64").to_pylist()
        rows = batch.column(blob_col).flatten()
        data, offsets = rows.values.to_numpy(zero_copy_only=True), rows.offsets.to_numpy()
        blobs += [data[s:e].tobytes() for s, e in zip(offsets[:-1], offsets[1:], strict=True)]
    order = np.argsort(np.asarray(times, np.int64), kind="stable")
    return np.asarray(times, np.int64)[order], [blobs[i] for i in order]


def source_chunks(chunks: list[rrc.Chunk], timeline: str, end_ns: int | None) -> Iterator[rrc.Chunk]:
    for chunk in chunks:
        if end_ns is None or chunk.is_static or timeline not in (batch := chunk.to_record_batch()).schema.names:
            yield chunk
        elif (kept := batch.filter(batch.column(timeline).cast("int64").to_numpy() <= end_ns)).num_rows:
            yield from rrc.Chunk.from_record_batch(kept)


def png_u16(codes: UInt16[ndarray, "h w"]) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(codes).save(buf, format="PNG")
    return buf.getvalue()


def main(config: Config) -> None:
    chunks = list(rrc.RrdReader(config.source).store().stream())
    times, pngs = read_depth_pngs(chunks, config.depth_entity, config.timeline)
    require(config.frames is None or config.frames >= 1, f"frames must be positive, got {config.frames}")
    if config.frames is not None and config.frames < len(times):
        kept = int(np.searchsorted(times, times[config.frames - 1], side="right"))
        times, pngs = times[:kept], pngs[:kept]
    require(bool(pngs), f"no EncodedDepthImage blobs at {config.depth_entity} in {config.source}")
    depth_mm = np.stack([np.asarray(Image.open(io.BytesIO(p)), np.uint16) for p in pngs])
    codes, unit = to_codes(depth_mm)
    samples = encode_av1(codes, gop=config.gop)
    decoded = decode_av1(samples, *codes.shape[1:])
    require(np.array_equal(decoded, codes), "AV1 lossless round trip changed a code", RuntimeError)

    meter, (pinhole, depth_name), (n, h, w) = 1000.0 / unit, config.depth_entity.rsplit("/", 1), codes.shape
    error = np.abs(decoded.astype(np.float32) * np.float32(unit) - depth_mm)
    error_max = error.reshape(n, -1).max(axis=1)
    error_p99 = np.array([np.percentile(e[d > 0], 99) if (d > 0).any() else 0.0 for e, d in zip(error, depth_mm, strict=True)])
    variants = [(RAW, "Raw uint16 mm (DepthImage)", depth_mm[0].nbytes / 1e3, "reference"), (depth_name, "PNG mm (EncodedDepthImage)", sum(map(len, pngs)) / n / 1e3, "max err 0 (lossless)"), (VIDEO, "AV1 10-bit (DepthVideoStream)", sum(map(len, samples)) / n / 1e3, f"max err {error_max.max():.2f} mm")]
    rec = rr.RecordingStream("depth_video_viewer_comparison")
    rec.save(config.output)
    rec.send_chunks(source_chunks(chunks, config.timeline, int(times[-1]) if config.frames is not None else None))
    index, code_range, fill = [rr.TimeColumn(config.timeline, duration=times.astype("timedelta64[ns]"))], (0.0, config.range_mm / unit), config.point_fill_ratio
    log_depth_video(f"{pinhole}/{VIDEO}", samples, times, DepthVideoProperties(LinearCodes(meter), rr.components.Colormap.Turbo, code_range, fill), timeline=config.timeline, recording=rec)
    rr.log(f"{pinhole}/{CODES_PNG}", rr.EncodedDepthImage.from_fields(media_type="image/png", meter=meter, depth_range=code_range, colormap="turbo", point_fill_ratio=fill), static=True, recording=rec)
    rr.send_columns(f"{pinhole}/{CODES_PNG}", indexes=index, columns=rr.EncodedDepthImage.columns(blob=[png_u16(c) for c in codes]), recording=rec)
    rr.log(f"{pinhole}/{RAW}", rr.DepthImage.from_fields(format=rr.components.ImageFormat(width=w, height=h, channel_datatype="U16"), meter=1000.0, depth_range=(0.0, config.range_mm), colormap="turbo", point_fill_ratio=fill), static=True, recording=rec)
    rr.send_columns(f"{pinhole}/{RAW}", indexes=index, columns=rr.DepthImage.columns(buffer=[d.tobytes() for d in depth_mm]), recording=rec)
    rr.log(config.depth_entity, rr.EncodedDepthImage.from_fields(depth_range=(0.0, config.range_mm), colormap="turbo", point_fill_ratio=fill), static=True, recording=rec)
    rr.log(f"{pinhole}/{ERROR}", rr.DepthImage.from_fields(format=rr.components.ImageFormat(width=w, height=h, channel_datatype="F32"), meter=1000.0, colormap="inferno", depth_range=(0.0, config.error_range_mm)), static=True, recording=rec)
    rr.send_columns(f"{pinhole}/{ERROR}", indexes=index, columns=rr.DepthImage.columns(buffer=[e.tobytes() for e in error]), recording=rec)
    for stat, values in (("max", error_max), ("p99", error_p99)):
        rr.send_columns(f"/errors/video/{stat}", indexes=index, columns=rr.Scalars.columns(scalars=values), recording=rec)
    camera, not_in_3d = pinhole.rsplit("/", 1)[0], [e for e, *_ in variants] + [CODES_PNG, ERROR]
    v2 = [rrb.Spatial2DView(name=f"{lbl}: {kb:.1f} kB/frame, {err}", origin=pinhole, contents=[f"$origin/{e}"]) for e, lbl, kb, err in variants]
    v3 = [rrb.Spatial3DView(name=f"{lbl}: {kb:.1f} kB/frame, {err}", origin=camera, contents=["$origin/**", *(f"- {pinhole}/{o}" for o in not_in_3d if o != e)], eye_controls=EYE, background=[20, 20, 24]) for e, lbl, kb, err in variants]
    emap = rrb.Spatial2DView(name=f"|video - raw| mm, 0-{config.error_range_mm:g} mm inferno: max {error_max.max():.2f} mm", origin=pinhole, contents=[f"$origin/{ERROR}"])
    rec.send_blueprint(rrb.Blueprint(rrb.Vertical(rrb.Horizontal(*v2), rrb.Horizontal(*v3), rrb.Horizontal(emap, rrb.TimeSeriesView(name="Video error per frame (mm): max and p99", origin="/errors"))), collapse_panels=True))
    rec.flush()
    print(f"{n} frames {w}x{h}, unit {unit:.4f} mm (meter {meter:.2f}), kB/frame: {', '.join(f'{e} {kb:.1f}' for e, _, kb, _ in variants)}; video error max {error_max.max():.3f} mm, p99 max {error_p99.max():.3f} mm -> {config.output}")
