"""Log `DepthVideoStream` with the stock rerun-sdk under its out-of-tree archetype descriptors."""

from dataclasses import dataclass

import rerun as rr
from jaxtyping import Int64
from numpy import ndarray

from depth_video_viewer.encode import LeRobotCodes, LinearCodes, LogCodes, require

ARCHETYPE: str = "rerun.archetypes.DepthVideoStream"


def _described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    return batch.described(rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type()))


@dataclass(frozen=True, slots=True)
class DepthVideoProperties:
    codes: LinearCodes | LogCodes | LeRobotCodes
    colormap: rr.components.Colormap | None = None
    depth_range: tuple[float, float] | None = None
    point_fill_ratio: float | None = None
    magnification_filter: rr.components.MagnificationFilter | None = None
    color_reference: str | None = None
    codec: rr.components.VideoCodec = rr.components.VideoCodec.AV1

    def __post_init__(self) -> None:
        require(isinstance(self.codes, (LinearCodes, LogCodes, LeRobotCodes)), "codes must specify a mapping, e.g. LinearCodes(meter=...)", TypeError)


def static_components(props: DepthVideoProperties) -> list[rr.DescribedComponentBatch]:
    require(props.codec in (rr.components.VideoCodec.AV1, rr.components.VideoCodec.H265), f"Unsupported depth codec {props.codec}")
    codes: LinearCodes | LogCodes | LeRobotCodes = props.codes
    batches: list[rr.DescribedComponentBatch] = [_described(rr.components.VideoCodecBatch([props.codec]), "codec")]
    if isinstance(codes, LinearCodes):
        batches.append(_described(rr.components.DepthMeterBatch([codes.meter]), "meter"))
    else:
        batches += [
            _described(rr.components.BoolBatch([isinstance(codes, LogCodes) or codes.use_log]), "use_log"),
            _described(rr.components.ScalarBatch([codes.depth_min]), "depth_min"),
            _described(rr.components.ScalarBatch([codes.depth_max]), "depth_max"),
        ]
        if isinstance(codes, LeRobotCodes):
            batches.append(_described(rr.components.ScalarBatch([codes.shift]), "shift"))
    optional: tuple[rr.DescribedComponentBatch | None, ...] = (
        _described(rr.components.ColormapBatch([props.colormap]), "colormap") if props.colormap is not None else None,
        _described(rr.components.ValueRangeBatch([list(props.depth_range)]), "depth_range") if props.depth_range is not None else None,
        _described(rr.components.FillRatioBatch([props.point_fill_ratio]), "point_fill_ratio") if props.point_fill_ratio is not None else None,
        _described(rr.components.MagnificationFilterBatch([props.magnification_filter]), "magnification_filter") if props.magnification_filter is not None else None,
        _described(rr.components.EntityPathBatch([props.color_reference]), "color_reference") if props.color_reference is not None else None,
    )
    return batches + [b for b in optional if b is not None]


def validate_samples(samples: list[bytes], times_ns: Int64[ndarray, "n"]) -> None:
    require(len(samples) == len(times_ns), f"{len(samples)} samples for {len(times_ns)} timestamps")
    require(not (times_ns[1:] < times_ns[:-1]).any(), "timestamps decrease: the viewer would decode the samples out of order")
    require(all(samples), "a zero-byte sample: the viewer cannot decode it (an empty batch, not an empty sample, clears)")


def log_depth_video(
    entity: str, samples: list[bytes], times_ns: Int64[ndarray, "n"], props: DepthVideoProperties,
    timeline: str = "video_time", recording: rr.RecordingStream | None = None,
) -> None:
    validate_samples(samples, times_ns)
    require(props.color_reference != "", "color_reference must name an entity (got an empty path)")
    rr.log(entity, static_components(props), static=True, recording=recording)
    sample: rr.DescribedComponentBatch = _described(rr.components.VideoSampleBatch(samples), "sample")
    index: rr.TimeColumn = rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))
    rr.send_columns(entity, indexes=[index], columns=[sample.partition()], recording=recording)
