"""Canonical Rerun blueprint for live Gaussian splat mapping (`exoego:v2` entity tree)."""

from dataclasses import dataclass
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb

RIG_CAM_ENTITY: str = "/world/rig_00/cam_00"
PINHOLE_ENTITY: str = "/world/rig_00/cam_00/pinhole"
VIDEO_ENTITY: str = "/world/rig_00/cam_00/pinhole/video"
MAP_ENTITY: str = "/world/runs/live_splat/splats"
TRAJECTORY_ENTITY: str = "/world/runs/live_splat/trajectory"
STATS_PREFIX: str = "/world/runs/live_splat/stats"


@dataclass(frozen=True, slots=True)
class LiveBlueprintConfig:
    """Target viewer URL or `.rbl` path for the live splat blueprint."""

    connect: str | None = None
    """gRPC URL of a running canonical Rerun viewer (e.g. `rerun+http://127.0.0.1:9876/proxy`)."""
    save: Path | None = None
    """Optional `.rbl` path to save the blueprint."""
    application_id: str = "live-splat"
    """Rerun application ID matching the live stream."""


def build_live_blueprint() -> rrb.Blueprint:
    """Large 3D splat map beside the source recording's `VideoStream` and training scalars."""
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                name="Live 3D Splat Map",
                origin="/world",
                contents=[
                    MAP_ENTITY,
                    RIG_CAM_ENTITY,
                    PINHOLE_ENTITY,
                    VIDEO_ENTITY,
                    TRAJECTORY_ENTITY,
                ],
                overrides={
                    TRAJECTORY_ENTITY: rrb.VisibleTimeRanges(
                        [
                            rrb.VisibleTimeRange(
                                "video_time",
                                start=rrb.TimeRangeBoundary.infinite(),
                                end=rrb.TimeRangeBoundary.cursor_relative(),
                            )
                        ]
                    )
                },
            ),
            rrb.Vertical(
                rrb.Spatial2DView(name="Camera Video", origin=VIDEO_ENTITY),
                rrb.TimeSeriesView(name="Training", origin=STATS_PREFIX),
                row_shares=[0.65, 0.35],
            ),
            column_shares=[0.74, 0.26],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
        collapse_panels=True,
    )


def main(config: LiveBlueprintConfig) -> None:
    """Send or save the live splat blueprint."""
    blueprint: rrb.Blueprint = build_live_blueprint()
    if config.save is not None:
        config.save.parent.mkdir(parents=True, exist_ok=True)
        blueprint.save(config.application_id, str(config.save))
    if config.connect is not None:
        rr.init(config.application_id, spawn=False)
        rr.connect_grpc(config.connect)
        rr.send_blueprint(blueprint)
