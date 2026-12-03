"""Case 2b of the lens 2D goldens (test_lens_viewer_2d.py), in its own file to keep that one under 1,000 lines.

A line whose radius is in metres crosses a logged field limit and is trimmed at the field's edge; near the trimmed end
its width must follow the edge point's range, not the range of the end outside the field.
"""

import numpy as np
import pytest
from jaxtyping import Bool, Float64, Int64
from lens_golden import Lens, PassResult
from test_lens_viewer_2d import METRIC_LINE, METRIC_RADIUS_M, NARROW, NARROW_LIMIT_DEG, Runs, runs  # noqa: F401 (runs: the shared pytest fixture)

pytestmark = pytest.mark.golden


def test_2b_a_metric_width_line_has_its_edge_points_width_where_the_field_trims_it(runs: Runs) -> None:  # noqa: F811 (the fixture)
    """Case 2b: a line with a radius in metres crosses NARROW's logged field limit and is trimmed at the field's edge. Its
    width is 2 * radius * f / range at each end, so near the trimmed end it must follow the edge point's range (0.096 m),
    not the outside end's (0.05 m). The drawn width changes linearly along the piece on screen, from the start's width
    (0.2 px) to the trimmed end's. Measured 8 to 16 image px before the edge (clear of the round cap), the oracle gives a
    mean width of 6.4 px. The old rule (the outside end's range, 20 px at the end) gives 12.2 px there. The tolerance,
    1.5 px, is well inside that 5.8 px gap."""
    lens: Lens = NARROW
    result: PassResult = runs.run(lens, "metric_line")
    a, b = METRIC_LINE
    # The edge point: bisect the segment for the last point inside the field (the oracle, in f64).
    t: Float64[np.ndarray, " k"] = np.linspace(0.0, 1.0, 200001)
    along: Float64[np.ndarray, "k 3"] = a[None] + t[:, None] * (b - a)[None]
    off_axis_deg: Float64[np.ndarray, " k"] = np.degrees(np.arctan2(np.hypot(along[:, 0], along[:, 1]), along[:, 2]))
    edge: Float64[np.ndarray, "3"] = along[int(np.nonzero(off_axis_deg > NARROW_LIMIT_DEG)[0][0]) - 1]
    ends: Float64[np.ndarray, "2 2"] = lens.project(np.stack([a, edge]))[0]
    u_start: float = float(ends[0, 0])
    u_edge: float = float(ends[1, 0])
    f: float = lens.k[0]
    width_start_px: float = 2.0 * METRIC_RADIUS_M * f / float(np.linalg.norm(a))
    width_edge_px: float = 2.0 * METRIC_RADIUS_M * f / float(np.linalg.norm(edge))
    # Green pixels at least half covered (linear blend over the grey image, read back as sRGB: G >= 189), per column.
    shot: Int64[np.ndarray, "h w 3"] = result.shot.astype(np.int64)
    green: Bool[np.ndarray, "h w"] = (shot[..., 1] >= 189) & (shot[..., 0] <= 80) & (shot[..., 2] <= 80)
    columns: Int64[np.ndarray, " c"] = np.arange(shot.shape[1])
    column_u: Float64[np.ndarray, " c"] = result.screen.to_image(np.stack([columns + 0.5, np.zeros(len(columns))], axis=1))[:, 0]
    near_edge: Bool[np.ndarray, " c"] = (column_u >= u_edge - 16.0) & (column_u <= u_edge - 8.0)
    assert near_edge.sum() >= 4, f"layout: {int(near_edge.sum())} window columns 8 to 16 px before the field edge"
    drawn_px: float = float(green[:, near_edge].sum(axis=0).mean()) / result.screen.sy
    s: Float64[np.ndarray, " c"] = (column_u[near_edge] - u_start) / (u_edge - u_start)
    expected_px: float = float((width_start_px + (width_edge_px - width_start_px) * s).mean())
    assert drawn_px > 1.0, f"the metric line is not drawn near the field edge at u = {u_edge:.1f}"
    assert abs(drawn_px - expected_px) <= 1.5, (
        f"near the trimmed end the line is {drawn_px:.2f} px wide; the edge point's range gives {expected_px:.2f} px"
    )
