"""Send or save the live `k1-splat` Rerun canonical-viewer blueprint.

Layout: large 3D Gaussian splat map (`/` with moving frustum and trajectory, 76% width)
on the left, small left RGB camera feed (`world/camera/rgb`, top-right) and live training
telemetry (`training`, bottom-right) on the right.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import rerun.blueprint as rrb


@dataclass(frozen=True, slots=True)
class LiveBlueprintConfig:
    """Configuration for sending or saving the `k1-splat` live canonical blueprint."""

    connect_url: str | None = None
    """Live gRPC viewer URL (e.g. `rerun+http://192.168.1.72:9879/proxy`)."""
    save_rbl: Path | None = None
    """Optional `.rbl` output path to save the blueprint alongside an `.rrd`."""
    application_id: str = "k1-splat"
    """Must match the `RecordingStreamBuilder::new(...)` application ID."""


def build_blueprint() -> rrb.Blueprint:
    """Construct the large-3D + small-left-video Rerun blueprint."""
    import rerun.blueprint as rrb

    view_3d = rrb.Spatial3DView(
        name="3D Gaussian Map (Live SOG)",
        origin="/",
        contents=["/world/**"],
        eye_controls=rrb.EyeControls3D(
            position=(-0.15, -0.35, 1.05),
            look_target=(0.95, 2.1, 0.55),
            eye_up=(0.0, 0.0, 1.0),
        ),
    )
    view_rgb = rrb.Spatial2DView(
        name="Left Camera (K1 544x448)",
        origin="/world/camera/rgb",
    )
    view_stats = rrb.TimeSeriesView(
        name="Live Training",
        origin="/training",
    )
    return rrb.Blueprint(
        rrb.Horizontal(
            view_3d,
            rrb.Vertical(view_rgb, view_stats, row_shares=[0.62, 0.38]),
            column_shares=[0.76, 0.24],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="collapsed"),
    )


def main(config: LiveBlueprintConfig) -> None:
    """Send the blueprint to a live Rerun viewer and/or write it to `.rbl`."""
    import rerun as rr

    bp = build_blueprint()
    if config.save_rbl is not None:
        config.save_rbl.parent.mkdir(parents=True, exist_ok=True)
        bp.save(config.application_id, str(config.save_rbl))
        print(f"Saved blueprint -> {config.save_rbl}")
    if config.connect_url is not None:
        rr.init(config.application_id)
        rr.connect_grpc(config.connect_url)
        rr.send_blueprint(bp, make_active=True, make_default=True)
        rr.disconnect()
        print(f"Sent blueprint -> {config.connect_url}")
