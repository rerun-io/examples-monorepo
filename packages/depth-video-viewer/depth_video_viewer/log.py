"""Log a `DepthVideoStream` with the stock rerun-sdk.

The archetype exists only in the depth-video-viewer, so it is logged as built-in component types under its own
descriptors. They are the descriptors of the in-tree prototype (`rerun.archetypes.DepthVideoStream`), so one
recording works in both viewers. Out-of-tree scaffolding: a generated SDK archetype replaces this module once
`DepthVideoStream` ships in Rerun.
"""

from dataclasses import dataclass

import rerun as rr
from jaxtyping import Int64
from numpy import ndarray

from depth_video_viewer.encode import Libaom, LinearCodes, LogCodes, Nvenc

ARCHETYPE = "rerun.archetypes.DepthVideoStream"


def _described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    descriptor = rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type())
    return batch.described(descriptor)


@dataclass(frozen=True, slots=True)
class DepthVideoProperties:
    """The static part of a `DepthVideoStream`: how decoded codes map to depth and color."""

    codes: LinearCodes | LogCodes
    """How codes map to depth: `meter` for linear codes; `use_log` with `depth_min`, `depth_max`, `shift` for log codes."""
    encoder: Libaom | Nvenc
    """The encoder that wrote the samples: recorded as `encoder` (text) and `exact` (whether the decoded codes are the
    codes that were encoded), so a reader knows when the depth is lossy."""
    colormap: rr.components.Colormap | None = None
    """The viewer uses Rerun's depth colormap without it."""
    depth_range: tuple[float, float] | None = None
    """Visible range in decoded units: codes for linear codes (default [0, 2^bit_depth - 1]), metres for log codes
    (default [depth_min, depth_max])."""
    point_fill_ratio: float | None = None

    def __post_init__(self) -> None:
        if not self.encoder.exact and self.codes.guard == 0:
            raise ValueError(f"{self.encoder.describe()} turns holes (code 0) into small codes: give the codes a guard (NVENC_GUARD)")


def static_components(props: DepthVideoProperties) -> list[rr.DescribedComponentBatch]:
    """Codec (AV1), the code mapping and the display properties, to log once with `static=True`."""
    batches = [_described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec")]
    match props.codes:
        case LinearCodes(meter=meter):
            batches.append(_described(rr.components.DepthMeterBatch([meter]), "meter"))
        case LogCodes(depth_min=depth_min, depth_max=depth_max, shift=shift):
            batches.append(_described(rr.components.BoolBatch([True]), "use_log"))
            # Scalar is float64, so the viewer decodes with exactly the parameters the encoder used.
            batches += [
                _described(rr.components.ScalarBatch([value]), name)
                for name, value in (("depth_min", depth_min), ("depth_max", depth_max), ("shift", shift))
            ]
    if props.codes.guard:
        batches.append(_described(rr.components.ScalarBatch([float(props.codes.guard)]), "guard"))
    batches.append(_described(rr.components.TextBatch([props.encoder.describe()]), "encoder"))
    batches.append(_described(rr.components.BoolBatch([props.encoder.exact]), "exact"))
    if props.colormap is not None:
        batches.append(_described(rr.components.ColormapBatch([props.colormap]), "colormap"))
    if props.depth_range is not None:
        batches.append(_described(rr.components.ValueRangeBatch([list(props.depth_range)]), "depth_range"))
    if props.point_fill_ratio is not None:
        batches.append(_described(rr.components.FillRatioBatch([props.point_fill_ratio]), "point_fill_ratio"))
    return batches


def log_depth_video(
    entity: str,
    samples: list[bytes],
    times_ns: Int64[ndarray, "n"],
    props: DepthVideoProperties,
    timeline: str = "video_time",
    recording: rr.RecordingStream | None = None,
) -> None:
    """Log one AV1 sample per frame at `times_ns` on a duration timeline, plus the static components.

    The viewer decodes samples in time order, so the timestamps must not decrease (equal ones keep their order).
    """
    if len(samples) != len(times_ns):
        raise ValueError(f"{len(samples)} samples for {len(times_ns)} timestamps")
    if (times_ns[1:] < times_ns[:-1]).any():
        raise ValueError("timestamps decrease: the viewer would decode the samples out of order")
    if any(len(s) == 0 for s in samples):
        raise ValueError("a zero-byte sample: the viewer cannot decode it (an empty batch, not an empty sample, clears)")
    rr.log(entity, static_components(props), static=True, recording=recording)
    sample = _described(rr.components.VideoSampleBatch(samples), "sample")
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))],
        columns=[sample.partition()],
        recording=recording,
    )
