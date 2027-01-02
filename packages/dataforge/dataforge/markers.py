"""Motion-capture markers as labelled points (schema §15)."""

import rerun as rr
from jaxtyping import Float32
from numpy import ndarray


def log_markers(
    recording: rr.RecordingStream,
    path: str,
    labels: list[str],
    positions: Float32[ndarray, "t m 3"],
    *,
    colour: tuple[int, int, int],
    indexes: list[rr.TimeColumn],
) -> None:
    """One labelled marker set at ``path``, world metres: labels and style static, one row of every marker per time."""
    rr.log(path, rr.Points3D.from_fields(labels=labels, colors=colour, radii=0.008, show_labels=False), static=True, recording=recording)
    rr.send_columns(
        path,
        indexes=indexes,
        columns=rr.Points3D.columns(positions=positions.reshape(-1, 3)).partition([len(labels)] * len(positions)),
        recording=recording,
    )
