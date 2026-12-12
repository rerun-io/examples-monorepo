"""Log a `DepthVideoStream` with the stock rerun-sdk.

The archetype exists only in the depth-video-viewer, so it is logged as built-in component types under its own
descriptors. They are the descriptors of the in-tree prototype (`rerun.archetypes.DepthVideoStream`), so one
recording works in both viewers. Out-of-tree scaffolding: a generated SDK archetype replaces this module once
`DepthVideoStream` ships in Rerun.

Contract (format `DepthVideoStream`, version unchanged by optional fields): every field is a built-in component type
under the descriptor `DepthVideoStream:<field>` of archetype `rerun.archetypes.DepthVideoStream`, one value per row.
Static, logged once: `codec` (`VideoCodec`, required, AV1 or H265), `meter` (`DepthMeter`) or
`use_log` (`Bool`), `depth_min`, `depth_max` and optional LeRobot `shift` (all `Scalar`, metres). Optional `colormap` (`Colormap`),
`depth_range` (`ValueRange`, in codes or decoded metres), `point_fill_ratio` (`FillRatio`), `magnification_filter` (`MagnificationFilter`)
and `color_reference` (`EntityPath`). Temporal:
`sample` (`VideoSample`, one AV1 temporal unit or H.265 Annex B access unit per frame) on a duration timeline. `color_reference` names an entity whose
`VideoStream` is registered to the depth pixel grid (pixel (u, v) of the depth is pixel (u, v) of the colour frame, up
to a resolution scale); the 3D cloud then takes each point's colour from that frame instead of the colormap. The 2D
view keeps the colormap. A stock viewer draws nothing for the entity.
"""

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
    """The static part of a `DepthVideoStream`: how decoded codes map to depth and color."""

    codes: LinearCodes | LogCodes | LeRobotCodes
    """How codes map to depth: `meter` for linear codes; `use_log`, `depth_min`, `depth_max` (metres) for log codes. A shift selects LeRobot."""
    colormap: rr.components.Colormap | None = None
    """The viewer uses Rerun's depth colormap without it."""
    depth_range: tuple[float, float] | None = None
    """Visible range in codes (default [0, 2^bit_depth - 1]) or, for log and LeRobot, metres (default [depth_min, depth_max])."""
    point_fill_ratio: float | None = None
    """3D point radius as a fraction of the projected pixel size; the viewer uses 1.0 without it."""
    magnification_filter: rr.components.MagnificationFilter | None = None
    """The 2D image's filter when zoomed in, as for `DepthImage`; the viewer uses nearest without it."""
    color_reference: str | None = None
    """Entity path of a `VideoStream` registered to the depth (same camera, same pixel grid): the 3D cloud takes its
    colours from that video's frame at the same time. Without it the cloud uses the colormap."""
    codec: rr.components.VideoCodec = rr.components.VideoCodec.AV1

    def __post_init__(self) -> None:
        require(isinstance(self.codes, (LinearCodes, LogCodes, LeRobotCodes)), "codes must specify a mapping, e.g. LinearCodes(meter=...)", TypeError)

def static_components(props: DepthVideoProperties) -> list[rr.DescribedComponentBatch]:
    """Codec and the depth properties, to log once with `static=True`."""
    require(props.codec in (rr.components.VideoCodec.AV1, rr.components.VideoCodec.H265), f"Unsupported depth codec {props.codec}")
    codes: LinearCodes | LogCodes | LeRobotCodes = props.codes
    batches: list[rr.DescribedComponentBatch] = [_described(rr.components.VideoCodecBatch([props.codec]), "codec")]
    if isinstance(codes, LinearCodes):
        batches.append(_described(rr.components.DepthMeterBatch([codes.meter]), "meter"))
    else:
        require(isinstance(codes, (LogCodes, LeRobotCodes)), f"Unsupported depth codes: {type(codes).__name__}", TypeError)
        batches.append(_described(rr.components.BoolBatch([isinstance(codes, LogCodes) or codes.use_log]), "use_log"))
        batches.append(_described(rr.components.ScalarBatch([codes.depth_min]), "depth_min"))
        batches.append(_described(rr.components.ScalarBatch([codes.depth_max]), "depth_max"))
        if isinstance(codes, LeRobotCodes):
            batches.append(_described(rr.components.ScalarBatch([codes.shift]), "shift"))
    zoom: rr.components.MagnificationFilter | None = props.magnification_filter
    optional: tuple[rr.DescribedComponentBatch | None, ...] = (
        _described(rr.components.ColormapBatch([props.colormap]), "colormap") if props.colormap is not None else None,
        _described(rr.components.ValueRangeBatch([list(props.depth_range)]), "depth_range") if props.depth_range is not None else None,
        _described(rr.components.FillRatioBatch([props.point_fill_ratio]), "point_fill_ratio") if props.point_fill_ratio is not None else None,
        _described(rr.components.MagnificationFilterBatch([zoom]), "magnification_filter") if zoom is not None else None,
        _described(rr.components.EntityPathBatch([props.color_reference]), "color_reference") if props.color_reference is not None else None,
    )
    return batches + [batch for batch in optional if batch is not None]

def validate_samples(samples: list[bytes], times_ns: Int64[ndarray, "n"]) -> None:
    require(len(samples) == len(times_ns), f"{len(samples)} samples for {len(times_ns)} timestamps")
    require(not (times_ns[1:] < times_ns[:-1]).any(), "timestamps decrease: the viewer would decode the samples out of order")
    require(all(samples), "a zero-byte sample: the viewer cannot decode it (an empty batch, not an empty sample, clears)")

def log_depth_video(
    entity: str, samples: list[bytes], times_ns: Int64[ndarray, "n"], props: DepthVideoProperties,
    timeline: str = "video_time", recording: rr.RecordingStream | None = None,
) -> None:
    """Log one sample per frame at `times_ns` on a duration timeline, plus the static components.

    The viewer decodes samples in time order, so the timestamps must not decrease (equal ones keep their order).
    """
    validate_samples(samples, times_ns)
    require(props.color_reference != "", "color_reference must name an entity (got an empty path)")
    rr.log(entity, static_components(props), static=True, recording=recording)
    sample: rr.DescribedComponentBatch = _described(rr.components.VideoSampleBatch(samples), "sample")
    index: rr.TimeColumn = rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))
    rr.send_columns(entity, indexes=[index], columns=[sample.partition()], recording=recording)
