"""FORM-HOI base layer writer on a synthetic episode (videos stubbed)."""

from pathlib import Path

import numpy as np
import pytest
import rerun as rr
from test_form_hoi_source import make_episode


def test_a_video_short_of_frames_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a colour view whose re-encode dropped frames being published: every later layer and body row would then
    sit on the wrong video frame."""
    from dataforge.datasets import form_hoi_layers
    from dataforge.datasets.form_hoi_source import read_episode
    from dataforge.identity import SequenceIdentity

    episode = read_episode(make_episode(tmp_path))
    monkeypatch.setattr(form_hoi_layers, "log_video_stream", lambda *args, **kwargs: episode.count - 1)
    with rr.RecordingStream("dataforge", recording_id="short") as recording:
        recording.save(tmp_path / "base.rrd")
        with pytest.raises(ValueError, match=f"{episode.count - 1} video samples, expected {episode.count}"):
            form_hoi_layers.write_base(recording, episode, SequenceIdentity("form-hoi", (episode.sequence_id,)))


def floor_corners(rrd: Path) -> np.ndarray:
    """The floor layer's quad corners, world metres."""
    from conftest import read_back

    from dataforge.datasets.form_hoi_layers import FLOOR_PATH

    table = read_back(rrd).reader(index=None, contents=FLOOR_PATH).to_arrow_table()
    return np.array(table.column(f"{FLOOR_PATH}:Mesh3D:vertex_positions").to_pylist()[0], dtype=np.float64)


def check_floor(episode_dir: Path, tmp_path: Path) -> None:
    """The quad lies in the shipped floor plane within 1 mm, is centred under the rig (the camera centroid projected onto the
    plane) and reaches 2 m past every camera, in the square's own axes."""
    from dataforge.datasets.form_hoi_layers import write_floor
    from dataforge.datasets.form_hoi_source import read_episode

    episode = read_episode(episode_dir)
    target: Path = tmp_path / "floor.rrd"
    with rr.RecordingStream("dataforge", recording_id="floor") as recording:
        recording.save(target)
        write_floor(recording, episode)
    assert target.stat().st_size < 16_384  # ~200 B of geometry; the rest is the Arrow schemas of the chunk (6.5 KB measured)
    corners = floor_corners(target)
    normal = np.asarray(episode.ground_plane.plane[:3], dtype=np.float64)
    offset: float = episode.ground_plane.plane[3] / np.linalg.norm(normal)
    normal /= np.linalg.norm(normal)
    assert corners.shape == (4, 3) and np.abs(corners @ normal + offset).max() < 1e-3
    centres = np.array([camera.world_T_cam[:3, 3] for camera in episode.cameras])
    centroid = centres.mean(axis=0)
    under = centroid - (centroid @ normal + offset) * normal
    assert np.linalg.norm(corners.mean(axis=0) - under) < 1e-3
    u = (corners[1] - corners[0]) / np.linalg.norm(corners[1] - corners[0])
    half: float = float(np.linalg.norm(corners[1] - corners[0])) / 2
    in_plane = (centres - under) @ np.stack([u, np.cross(normal, u)]).T
    assert len(centres) == 4 and np.all(np.abs(in_plane) + 2.0 <= half + 1e-4)


def test_floor_layer_is_a_quad_in_the_floor_plane_under_the_rig(tmp_path: Path) -> None:
    """Catches the floor off the shipped plane (FORM-HOI's world is camera 0 in OpenCV axes, so the floor is not z = 0),
    centred at the world origin (camera 0) instead of under the rig, or short of a camera."""
    check_floor(make_episode(tmp_path / "raw"), tmp_path)


@pytest.mark.integration
def test_probe_episode_floor_layer_is_a_quad_in_its_tilted_floor_plane(tmp_path: Path) -> None:
    """The same on the probe episode's real calibration and its tilted fitted plane."""
    from conftest import FORM_HOI_PROBE

    if not (FORM_HOI_PROBE / "ground_plane.json").is_file():
        pytest.skip(f"needs the extracted FORM-HOI probe episode at {FORM_HOI_PROBE} (FORM_HOI_PROBE_EPISODE)")
    check_floor(FORM_HOI_PROBE, tmp_path)


def test_default_3d_view_draws_the_solid_floor_not_the_grid_and_panes_draw_neither() -> None:
    """Catches the base layer's line grid still drawn under the solid floor (Pablo, 2026-12-12: a solid floor instead of
    the grid), or the semi-transparent quad tinting the colour panes."""
    from dataforge.datasets.form_hoi import DRAWN_MODELS, pane_contents, world_contents
    from dataforge.datasets.form_hoi_layers import FLOOR_PATH, GROUND_PATH

    world = world_contents(DRAWN_MODELS)
    assert f"- {GROUND_PATH}" in world and not any(FLOOR_PATH in rule for rule in world)
    for rig in range(4):
        assert {f"- {GROUND_PATH}", f"- {FLOOR_PATH}"} <= set(pane_contents(rig, DRAWN_MODELS))
