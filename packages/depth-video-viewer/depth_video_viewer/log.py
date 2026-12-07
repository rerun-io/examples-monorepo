"""Log a `DepthVideoStream` with the stock rerun-sdk.

The archetype exists only in the depth-video-viewer, so it is logged as built-in component types under its own
descriptors. They are the descriptors of the in-tree prototype (`rerun.archetypes.DepthVideoStream`), so one
recording works in both viewers. Out-of-tree scaffolding: a generated SDK archetype replaces this module once
`DepthVideoStream` ships in Rerun.

Contract (format `DepthVideoStream`, version unchanged by optional fields): every field is a built-in component type
under the descriptor `DepthVideoStream:<field>` of archetype `rerun.archetypes.DepthVideoStream`, one value per row.
Static, logged once: `codec` (`VideoCodec`, required, AV1), `meter` (`DepthMeter`), optional `colormap` (`Colormap`),
`depth_range` (`ValueRange`, in codes), `point_fill_ratio` (`FillRatio`), `magnification_filter` (`MagnificationFilter`)
and `color_reference` (`EntityPath`). Temporal:
`sample` (`VideoSample`, one AV1 temporal unit per frame) on a duration timeline, and optionally `is_keyframe`
(`IsKeyframe`, from the bitstream) beside it: the viewer finds keyframes itself, but the Rerun dataloader's video decoder
needs the markers to fetch a frame's window from its keyframe. `color_reference` names an entity whose
`VideoStream` is registered to the depth pixel grid (pixel (u, v) of the depth is pixel (u, v) of the colour frame, up
to a resolution scale); the 3D cloud then takes each point's colour from that frame instead of the colormap. The 2D
view keeps the colormap. A stock viewer draws nothing for the entity.
"""

from dataclasses import dataclass

import numpy as np
import rerun as rr
from jaxtyping import Int64
from numpy import ndarray
from rerun.experimental.video import detect_gop_start

ARCHETYPE = "rerun.archetypes.DepthVideoStream"


def _described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    descriptor = rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type())
    return batch.described(descriptor)


@dataclass(frozen=True, slots=True)
class DepthVideoProperties:
    """The static part of a `DepthVideoStream`: how decoded codes map to depth and color."""

    meter: float
    """Decoded codes per meter. For codes in units of `u` millimetres this is `1000 / u`."""
    colormap: rr.components.Colormap | None = None
    """The viewer uses Rerun's depth colormap without it."""
    depth_range: tuple[float, float] | None = None
    """Visible range in codes; the viewer uses [0, 2^bit_depth - 1] without it."""
    point_fill_ratio: float | None = None
    """3D point radius as a fraction of the projected pixel size; the viewer uses 1.0 without it."""
    magnification_filter: rr.components.MagnificationFilter | None = None
    """The 2D image's filter when zoomed in, as for `DepthImage`; the viewer uses nearest without it."""
    color_reference: str | None = None
    """Entity path of a `VideoStream` registered to the depth (same camera, same pixel grid): the 3D cloud takes its
    colours from that video's frame at the same time. Without it the cloud uses the colormap."""


def static_components(props: DepthVideoProperties) -> list[rr.DescribedComponentBatch]:
    """Codec (AV1) and the depth properties, to log once with `static=True`."""
    batches = [
        _described(rr.components.VideoCodecBatch([rr.components.VideoCodec.AV1]), "codec"),
        _described(rr.components.DepthMeterBatch([props.meter]), "meter"),
    ]
    if props.colormap is not None:
        batches.append(_described(rr.components.ColormapBatch([props.colormap]), "colormap"))
    if props.depth_range is not None:
        batches.append(_described(rr.components.ValueRangeBatch([list(props.depth_range)]), "depth_range"))
    if props.point_fill_ratio is not None:
        batches.append(_described(rr.components.FillRatioBatch([props.point_fill_ratio]), "point_fill_ratio"))
    if props.magnification_filter is not None:
        batches.append(_described(rr.components.MagnificationFilterBatch([props.magnification_filter]), "magnification_filter"))
    if props.color_reference is not None:
        batches.append(_described(rr.components.EntityPathBatch([props.color_reference]), "color_reference"))
    return batches


def log_depth_video(
    entity: str,
    samples: list[bytes],
    times_ns: Int64[ndarray, "n"],
    props: DepthVideoProperties,
    timeline: str = "video_time",
    recording: rr.RecordingStream | None = None,
    *,
    keyframes: bool = False,
) -> None:
    """Log one AV1 sample per frame at `times_ns` on a duration timeline, plus the static components.

    The viewer decodes samples in time order, so the timestamps must not decrease (equal ones keep their order).
    With `keyframes`, each sample also carries its `is_keyframe` marker, read from the bitstream, so the Rerun
    dataloader can decode the stream at random.
    """
    if len(samples) != len(times_ns):
        raise ValueError(f"{len(samples)} samples for {len(times_ns)} timestamps")
    if (np.diff(times_ns) < 0).any():
        raise ValueError("timestamps decrease: the viewer would decode the samples out of order")
    if not props.meter > 0:
        raise ValueError(f"meter must be positive, got {props.meter}")
    if props.color_reference is not None and not props.color_reference:
        raise ValueError("color_reference must name an entity (got an empty path)")
    rr.log(entity, static_components(props), static=True, recording=recording)
    columns = [_described(rr.components.VideoSampleBatch(samples), "sample").partition()]
    if keyframes:
        markers = [detect_gop_start(sample, rr.components.VideoCodec.AV1) for sample in samples]
        columns.append(_described(rr.components.IsKeyframeBatch(markers), "is_keyframe").partition())
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))],
        columns=columns,
        recording=recording,
    )
