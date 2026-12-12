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

from depth_video_viewer.encode import LeRobotCodes, LinearCodes, LogCodes

ARCHETYPE = "rerun.archetypes.DepthVideoStream"


def _described(batch: rr.ComponentBatchMixin, field: str) -> rr.DescribedComponentBatch:
    descriptor = rr.ComponentDescriptor(f"DepthVideoStream:{field}", archetype=ARCHETYPE, component_type=batch.component_type())
    return batch.described(descriptor)


@dataclass(frozen=True, slots=True)
class DepthVideoProperties:
    """The static part of a `DepthVideoStream`: how decoded codes map to depth and color."""

    codes: LinearCodes | LogCodes | LeRobotCodes
    """How codes map to depth: `meter` for linear codes; `use_log`, `depth_min`, `depth_max` (metres) for log codes. A shift selects LeRobot."""
    colormap: rr.components.Colormap | None = None
    """The viewer uses Rerun's depth colormap without it."""
    depth_range: tuple[float, float] | None = None
    """Visible range in decoded units: codes for linear codes (default [0, 2^bit_depth - 1]), metres for log or LeRobot codes
    (default [depth_min, depth_max])."""
    point_fill_ratio: float | None = None
    """3D point radius as a fraction of the projected pixel size; the viewer uses 1.0 without it."""
    magnification_filter: rr.components.MagnificationFilter | None = None
    """The 2D image's filter when zoomed in, as for `DepthImage`; the viewer uses nearest without it."""
    color_reference: str | None = None
    """Entity path of a `VideoStream` registered to the depth (same camera, same pixel grid): the 3D cloud takes its
    colours from that video's frame at the same time. Without it the cloud uses the colormap."""
    codec: rr.components.VideoCodec = rr.components.VideoCodec.AV1
    """Rerun VideoStream codec. H265 requires a native viewer with FFmpeg."""

    def __post_init__(self) -> None:
        if not isinstance(self.codes, (LinearCodes, LogCodes, LeRobotCodes)):
            raise TypeError("codes must be LinearCodes, LogCodes or LeRobotCodes. Use LinearCodes(meter=...) for a linear scale.")


def static_components(props: DepthVideoProperties) -> list[rr.DescribedComponentBatch]:
    """Codec and the depth properties, to log once with `static=True`."""
    if props.codec not in (rr.components.VideoCodec.AV1, rr.components.VideoCodec.H265):
        raise ValueError(f"Unsupported depth codec {props.codec}")
    batches = [_described(rr.components.VideoCodecBatch([props.codec]), "codec")]
    match props.codes:
        case LinearCodes(meter=meter):
            batches.append(_described(rr.components.DepthMeterBatch([meter]), "meter"))
        case LogCodes() | LeRobotCodes() as codes:
            use_log: bool = isinstance(codes, LogCodes) or codes.use_log
            # Scalar is float64, so the viewer decodes with exactly the range the encoder used.
            batches += [
                _described(rr.components.BoolBatch([use_log]), "use_log"),
                _described(rr.components.ScalarBatch([codes.depth_min]), "depth_min"),
                _described(rr.components.ScalarBatch([codes.depth_max]), "depth_max"),
            ]
            if isinstance(codes, LeRobotCodes):
                batches.append(_described(rr.components.ScalarBatch([codes.shift]), "shift"))
        case _:
            raise TypeError(f"Unsupported depth codes: {type(props.codes).__name__}")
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
) -> None:
    """Log one sample per frame at `times_ns` on a duration timeline, plus the static components.

    The viewer decodes samples in time order, so the timestamps must not decrease (equal ones keep their order).
    """
    if len(samples) != len(times_ns):
        raise ValueError(f"{len(samples)} samples for {len(times_ns)} timestamps")
    if (times_ns[1:] < times_ns[:-1]).any():
        raise ValueError("timestamps decrease: the viewer would decode the samples out of order")
    if any(len(s) == 0 for s in samples):
        raise ValueError("a zero-byte sample: the viewer cannot decode it (an empty batch, not an empty sample, clears)")
    if props.color_reference is not None and not props.color_reference:
        raise ValueError("color_reference must name an entity (got an empty path)")
    rr.log(entity, static_components(props), static=True, recording=recording)
    sample = _described(rr.components.VideoSampleBatch(samples), "sample")
    rr.send_columns(
        entity,
        indexes=[rr.TimeColumn(timeline, duration=times_ns.astype("timedelta64[ns]"))],
        columns=[sample.partition()],
        recording=recording,
    )
