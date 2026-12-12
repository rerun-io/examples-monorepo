import subprocess
from io import BytesIO
from typing import Literal

import numpy as np
import rerun as rr
from jaxtyping import Int64, UInt8
from numpy import ndarray
from PIL import Image

from depth_video_viewer.encode import MAX_GOP, join_ivf, require, split_hevc, split_ivf
from depth_video_viewer.log import validate_samples


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    with Image.open(BytesIO(blob), formats=["PNG"]) as image:
        require(image.mode in ("P", "L", "1"), f"expected indexed or grayscale PNG of at most 8 bits, got {image.mode}")
        labels: UInt8[ndarray, "h w"] = np.asarray(image, dtype=np.uint8)
        # Pillow expands sub-byte grayscale to full range.
        return labels >> (8 - blob[24]) if image.mode == "L" and blob[24] < 8 else labels

def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    require(labels.dtype == np.uint8 and labels.ndim == 2 and labels.size > 0, "expected a nonempty uint8 mask")
    maximum: int = int(labels.max())
    bits: int = next(b for b in (1, 2, 4, 8) if maximum < 1 << b)
    image: Image.Image = Image.fromarray(labels)
    if bits < 8:
        image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    output: BytesIO = BytesIO()
    image.save(output, format="PNG", bits=bits)
    blob: bytes = output.getvalue()
    require(np.array_equal(labels, decode_segmentation_png(blob)), "PNG changed class IDs", RuntimeError)
    return blob

def _ffmpeg(data: bytes, args: list[str]) -> bytes:
    return subprocess.check_output(["ffmpeg", "-v", "error", "-xerror", "-max_pixels", "134217728", *args, "-"], input=data, timeout=120)

def _video_input(labels: UInt8[ndarray, "n h w"], gop: int, pixel_format: str) -> list[str]:
    require(labels.dtype == np.uint8 and labels.ndim == 3 and labels.size > 0, "expected nonempty uint8 masks")
    require(1 <= gop <= MAX_GOP, f"gop must be in [1, {MAX_GOP}]")
    _, height, width = labels.shape
    return ["-f", "rawvideo", "-pix_fmt", pixel_format, "-color_range", "pc", "-s", f"{width}x{height}", "-r", "30", "-i", "-", "-color_range", "pc"]

def decode_segmentation_av1(samples: list[bytes], height: int, width: int) -> UInt8[ndarray, "n h w"]:
    raw: bytes = _ffmpeg(join_ivf(samples, height, width), ["-f", "ivf", "-i", "pipe:0", "-pix_fmt", "gray", "-f", "rawvideo"])
    return np.frombuffer(raw, np.uint8).reshape(len(samples), height, width)

def encode_segmentation_av1(
    labels: UInt8[ndarray, "n h w"], *, gop: int = 30, preset: Literal["allintra", "realtime"] = "allintra", cpu_used: int = 6, threads: int = 8
) -> list[bytes]:
    args: list[str] = _video_input(labels, gop, "gray") + ["-g", "0" if preset == "allintra" else str(gop), "-crf", "0", "-c:v", "libaom-av1"]
    args += ["-usage", preset, "-cpu-used", str(cpu_used), "-threads", str(threads), "-lag-in-frames", "0", "-aom-params", "lossless=1", "-f", "ivf"]
    samples: list[bytes] = split_ivf(_ffmpeg(labels.tobytes(), args))
    require(np.array_equal(labels, decode_segmentation_av1(samples, *labels.shape[1:])), "AV1 changed class IDs", RuntimeError)
    return samples

def decode_segmentation_hevc(samples: list[bytes], height: int, width: int) -> UInt8[ndarray, "n h w"]:
    raw: bytes = _ffmpeg(b"".join(samples), ["-f", "hevc", "-i", "pipe:0", "-vf", "extractplanes=y", "-f", "rawvideo"])
    return np.frombuffer(raw, np.uint8).reshape(len(samples), height, width)

def encode_segmentation_hevc(labels: UInt8[ndarray, "n h w"], *, gop: int = 30, encoder: Literal["libx265", "hevc_nvenc"] = "libx265") -> list[bytes]:
    args: list[str] = _video_input(labels, gop, "yuv420p") + ["-g", str(gop), "-c:v", encoder, "-bf", "0"]
    n, height, width = labels.shape
    require(height % 2 == width % 2 == 0, "HEVC 4:2:0 needs even dimensions")
    yuv: UInt8[ndarray, "n frame_bytes"] = np.pad(labels.reshape(n, -1), ((0, 0), (0, height * width // 2)), constant_values=128)
    x265: str = "lossless=1:bframes=0:open-gop=0:repeat-headers=1:pools=2:log-level=error"
    args += ["-x265-params", x265] if encoder == "libx265" else ["-tune", "lossless", "-preset", "p7"]
    stream: bytes = _ffmpeg(yuv.tobytes(), [*args, "-f", "hevc"])
    probe: list[str] = ["ffprobe", "-v", "error", "-f", "hevc", "-show_entries", "packet=size", "-of", "csv=p=0", "-"]
    samples: list[bytes] = split_hevc(stream, list(map(int, subprocess.check_output(probe, input=stream).splitlines())), n, RuntimeError)
    require(np.array_equal(labels, decode_segmentation_hevc(samples, height, width)), "HEVC changed class IDs", RuntimeError)
    return samples

def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))

def _style(name: str, opacity: float | None, draw_order: float | None) -> list[rr.DescribedComponentBatch]:
    return [_field(name, field, batch([value])) for field, batch, value in (
        ("opacity", rr.components.OpacityBatch, opacity), ("draw_order", rr.components.DrawOrderBatch, draw_order)) if value is not None]

def log_encoded_segmentation_image(
    entity: str, blob: bytes, *, opacity: float | None = None, draw_order: float | None = None,
    static: bool = False, recording: rr.RecordingStream | None = None,
) -> None:
    name: str = "EncodedSegmentationImage"
    data: rr.DescribedComponentBatch = _field(name, "blob", rr.components.BlobBatch([blob]))
    mime: rr.DescribedComponentBatch = _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"]))
    rr.log(entity, [data, mime, *_style(name, opacity, draw_order)], static=static, recording=recording)

def log_segmentation_video(
    entity: str, samples: list[bytes], times_ns: Int64[ndarray, "n"], *, codec: rr.components.VideoCodec = rr.components.VideoCodec.AV1,
    timeline: str = "video_time", opacity: float | None = None, draw_order: float | None = None, recording: rr.RecordingStream | None = None,
) -> None:
    require(codec in (rr.components.VideoCodec.AV1, rr.components.VideoCodec.H265), "segmentation needs AV1 or H265")
    require(bool(samples), "expected one or more samples")
    validate_samples(samples, times_ns)
    name: str = "SegmentationVideoStream"
    video: rr.DescribedComponentBatch = _field(name, "codec", rr.components.VideoCodecBatch([codec]))
    rr.log(entity, [video, *_style(name, opacity, draw_order)], static=True, recording=recording)
    sample: rr.DescribedComponentBatch = _field(name, "sample", rr.components.VideoSampleBatch(samples))
    index: rr.TimeColumn = rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))
    rr.send_columns(entity, indexes=[index], columns=[sample.partition()], recording=recording)
