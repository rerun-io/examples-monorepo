"""Lossless class IDs for the canonical viewer. Stock viewers draw neither archetype.

Version 1 uses one built-in component value per row under rerun.archetypes.<name>, descriptor <name>:<field>.
EncodedSegmentationImage logs blob (Blob, list<uint8>) and media_type (MediaType, UTF-8) at the current time.
SegmentationVideoStream logs codec (VideoCodec, uint32) once statically and sample (VideoSample, list<uint8>)
per frame on a duration timeline. Optional opacity (Opacity) and draw_order (DrawOrder) are float32, logged
with the image or the static codec. Log AnnotationContext on the entity or an ancestor to assign labels and colors.
"""

import subprocess
from io import BytesIO
from typing import Literal

import numpy as np
import rerun as rr
from jaxtyping import Int64, UInt8
from numpy import ndarray
from PIL import Image

from depth_video_viewer.encode import MAX_GOP, join_ivf, split_ivf


def decode_segmentation_png(blob: bytes) -> UInt8[ndarray, "h w"]:
    """Read the palette indices or unscaled grayscale samples of an 8-bit or narrower mask."""
    with Image.open(BytesIO(blob), formats=["PNG"]) as image:
        if image.mode not in ("P", "L", "1"):
            raise ValueError(f"expected indexed or grayscale PNG of at most 8 bits, got {image.mode}")
        labels: UInt8[ndarray, "h w"] = np.asarray(image, dtype=np.uint8)
        # Pillow expands 2/4-bit gray to the full byte range. Palette indices and booleans are already IDs.
        bits: int = blob[24]
        if image.mode == "L" and bits < 8:
            return labels >> (8 - bits)
        return labels


def _check_exact(expected: UInt8[ndarray, "..."], decoded: UInt8[ndarray, "..."]) -> None:
    if decoded.shape != expected.shape:
        raise RuntimeError(f"expected {expected.shape} labels, decoded {decoded.shape}")
    wrong: int = int(np.count_nonzero(decoded != expected))
    if wrong:
        raise RuntimeError(f"lossless segmentation round trip changed {wrong} class IDs")


def encode_segmentation_png(labels: UInt8[ndarray, "h w"]) -> bytes:
    """Encode the smallest PNG sample width that holds every ID and verify every pixel."""
    if labels.dtype != np.uint8 or labels.ndim != 2 or not labels.size:
        raise ValueError("expected a nonempty uint8 mask")
    maximum: int = int(labels.max())
    bits: int = next(b for b in (1, 2, 4, 8) if maximum < 1 << b)
    image: Image.Image = Image.fromarray(labels)
    if bits < 8:
        # Pillow can pack sub-byte palette indices without quantizing or remapping sparse IDs.
        image.putpalette(bytes(i for i in range(1 << bits) for _ in range(3)))
    output: BytesIO = BytesIO()
    image.save(output, format="PNG", bits=bits)
    blob: bytes = output.getvalue()
    _check_exact(labels, decode_segmentation_png(blob))
    return blob


def _ffmpeg(data: bytes, args: list[str]) -> bytes:
    cmd: list[str] = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-xerror", *args, "pipe:1"]
    return subprocess.run(cmd, input=data, stdout=subprocess.PIPE, check=True).stdout


def _video_input(labels: UInt8[ndarray, "n h w"], gop: int, pixel_format: str) -> list[str]:
    if labels.dtype != np.uint8 or labels.ndim != 3 or not labels.size:
        raise ValueError("expected nonempty uint8 masks")
    if not 1 <= gop <= MAX_GOP:
        raise ValueError(f"gop must be in [1, {MAX_GOP}]")
    _, height, width = labels.shape
    # A limited-range conversion would collapse neighboring IDs, even with a lossless codec.
    return [
        "-f",
        "rawvideo",
        "-pix_fmt",
        pixel_format,
        "-color_range",
        "pc",
        "-s",
        f"{width}x{height}",
        "-r",
        "30",
        "-i",
        "pipe:0",
        "-color_range",
        "pc",
    ]


def decode_segmentation_av1(samples: list[bytes], height: int, width: int) -> UInt8[ndarray, "n h w"]:
    """Decode AV1 monochrome temporal units into class IDs."""
    raw: bytes = _ffmpeg(join_ivf(samples, height, width), ["-f", "ivf", "-i", "pipe:0", "-pix_fmt", "gray", "-f", "rawvideo"])
    return np.frombuffer(raw, np.uint8).reshape(len(samples), height, width)


def encode_segmentation_av1(
    labels: UInt8[ndarray, "n h w"], *, gop: int = 30, preset: Literal["allintra", "realtime"] = "allintra", cpu_used: int = 6, threads: int = 8
) -> list[bytes]:
    """Return one checked, lossless AV1 temporal unit per frame. All-intra forces a GOP of one."""
    args: list[str] = _video_input(labels, gop, "gray")
    args += ["-g", "0" if preset == "allintra" else str(gop), "-crf", "0"]
    args += [
        "-c:v",
        "libaom-av1",
        "-usage",
        preset,
        "-cpu-used",
        str(cpu_used),
        "-threads",
        str(threads),
        "-lag-in-frames",
        "0",
        "-aom-params",
        "lossless=1",
        "-f",
        "ivf",
    ]
    samples: list[bytes] = split_ivf(_ffmpeg(labels.tobytes(), args))
    _check_exact(labels, decode_segmentation_av1(samples, *labels.shape[1:]))
    return samples


def decode_segmentation_hevc(samples: list[bytes], height: int, width: int) -> UInt8[ndarray, "n h w"]:
    """Read the raw Y plane without a YUV-to-gray range conversion."""
    raw: bytes = _ffmpeg(b"".join(samples), ["-f", "hevc", "-i", "pipe:0", "-vf", "extractplanes=y", "-f", "rawvideo"])
    return np.frombuffer(raw, np.uint8).reshape(len(samples), height, width)


def encode_segmentation_hevc(labels: UInt8[ndarray, "n h w"], *, gop: int = 30, encoder: Literal["libx265", "hevc_nvenc"] = "libx265") -> list[bytes]:
    """Return one lossless Annex B access unit per frame in presentation order."""
    args: list[str] = _video_input(labels, gop, "yuv420p")
    n, height, width = labels.shape
    if height % 2 or width % 2:
        raise ValueError("HEVC 4:2:0 needs even dimensions")
    pixels: int = height * width
    yuv: UInt8[ndarray, "n frame_bytes"] = np.full((n, pixels + pixels // 2), 128, dtype=np.uint8)
    yuv[:, :pixels] = labels.reshape(n, pixels)
    args += ["-g", str(gop), "-c:v", encoder, "-bf", "0"]
    if encoder == "libx265":
        args += ["-x265-params", "lossless=1:bframes=0:open-gop=0:repeat-headers=1:pools=2:log-level=error"]
    else:
        args += ["-tune", "lossless", "-preset", "p7"]
    stream: bytes = _ffmpeg(yuv.tobytes(), [*args, "-f", "hevc"])
    # A frame can contain several NAL units. Let FFmpeg's HEVC parser find access-unit boundaries.
    probe: list[str] = ["ffprobe", "-loglevel", "error", "-f", "hevc", "-show_entries", "packet=size", "-of", "csv=p=0", "pipe:0"]
    sizes: bytes = subprocess.run(probe, input=stream, stdout=subprocess.PIPE, check=True).stdout
    samples: list[bytes] = []
    offset: int = 0
    for size in sizes.splitlines():
        end: int = offset + int(size)
        samples.append(stream[offset:end])
        offset = end
    if offset != len(stream) or len(samples) != n:
        raise RuntimeError(f"HEVC produced {len(samples)} samples for {n} frames, consumed {offset}/{len(stream)} bytes")
    _check_exact(labels, decode_segmentation_hevc(samples, height, width))
    return samples


def _field(name: str, field: str, batch: rr.ComponentBatchMixin) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"{name}:{field}", archetype=f"rerun.archetypes.{name}", component_type=batch.component_type()))


def _style(name: str, opacity: float | None, draw_order: float | None) -> list[rr.DescribedComponentBatch]:
    batches: list[rr.DescribedComponentBatch] = []
    if opacity is not None:
        batches.append(_field(name, "opacity", rr.components.OpacityBatch([opacity])))
    if draw_order is not None:
        batches.append(_field(name, "draw_order", rr.components.DrawOrderBatch([draw_order])))
    return batches


def log_encoded_segmentation_image(
    entity: str,
    blob: bytes,
    *,
    opacity: float | None = None,
    draw_order: float | None = None,
    static: bool = False,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log a class-ID PNG at the current time, or once for a static mask."""
    name: str = "EncodedSegmentationImage"
    batches: list[rr.DescribedComponentBatch] = [
        _field(name, "blob", rr.components.BlobBatch([blob])),
        _field(name, "media_type", rr.components.MediaTypeBatch(["image/png"])),
        *_style(name, opacity, draw_order),
    ]
    rr.log(entity, batches, static=static, recording=recording)


def log_segmentation_video(
    entity: str,
    samples: list[bytes],
    times_ns: Int64[ndarray, "n"],
    *,
    codec: rr.components.VideoCodec = rr.components.VideoCodec.AV1,
    timeline: str = "video_time",
    opacity: float | None = None,
    draw_order: float | None = None,
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log a static VideoCodec and one lossless VideoSample per timestamp, in decode order."""
    if codec not in (rr.components.VideoCodec.AV1, rr.components.VideoCodec.H265):
        raise ValueError("segmentation needs AV1 or H265")
    if not samples or len(samples) != len(times_ns):
        raise ValueError(f"expected one or more samples, got {len(samples)} samples for {len(times_ns)} timestamps")
    if (times_ns[1:] < times_ns[:-1]).any():
        raise ValueError("timestamps decrease, which changes decode order")
    if not all(samples):
        raise ValueError("a zero-byte sample cannot be decoded")
    name: str = "SegmentationVideoStream"
    batches = [_field(name, "codec", rr.components.VideoCodecBatch([codec])), *_style(name, opacity, draw_order)]
    rr.log(entity, batches, static=True, recording=recording)
    sample = _field(name, "sample", rr.components.VideoSampleBatch(samples))
    rr.send_columns(
        entity, indexes=[rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))], columns=[sample.partition()], recording=recording
    )
