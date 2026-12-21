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


def check_floor(episode_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The floor derived from a written base layer (videos stubbed) lies in the shipped floor plane within 1 mm, is centred
    under the rig (the camera centroid projected onto the plane) and reaches 2 m past every camera, in the square's own axes."""
    from dataforge.datasets import form_hoi_layers
    from dataforge.datasets.form_hoi_source import read_episode
    from dataforge.identity import SequenceIdentity

    episode = read_episode(episode_dir)
    monkeypatch.setattr(form_hoi_layers, "log_video_stream", lambda *args, **kwargs: episode.count)
    base: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("dataforge", recording_id="floor") as recording:
        recording.save(base)
        form_hoi_layers.write_base(recording, episode, SequenceIdentity("form-hoi", (episode.sequence_id,)))
    plane, centres_from_base = form_hoi_layers.floor_inputs(base)
    assert plane == episode.ground_plane.plane
    np.testing.assert_allclose(centres_from_base, [camera.world_T_cam[:3, 3] for camera in episode.cameras], atol=1e-5)
    target: Path = tmp_path / "floor.rrd"
    with rr.RecordingStream("dataforge", recording_id="floor") as recording:
        recording.save(target)
        form_hoi_layers.write_floor(recording, base)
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


def test_floor_layer_is_a_quad_in_the_floor_plane_under_the_rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches the floor off the shipped plane (FORM-HOI's world is camera 0 in OpenCV axes, so the floor is not z = 0),
    centred at the world origin (camera 0) instead of under the rig, or short of a camera; and camera centres misread from
    the base layer (its transforms are cam_from_world, and Rerun stores mat3x3 column-major)."""
    check_floor(make_episode(tmp_path / "raw"), tmp_path, monkeypatch)


@pytest.mark.integration
def test_probe_episode_floor_layer_is_a_quad_in_its_tilted_floor_plane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The same on the probe episode's real calibration and its tilted fitted plane."""
    from conftest import FORM_HOI_PROBE

    if not (FORM_HOI_PROBE / "ground_plane.json").is_file():
        pytest.skip(f"needs the extracted FORM-HOI probe episode at {FORM_HOI_PROBE} (FORM_HOI_PROBE_EPISODE)")
    check_floor(FORM_HOI_PROBE, tmp_path, monkeypatch)


def test_default_3d_view_draws_the_solid_floor_not_the_grid_and_panes_draw_neither() -> None:
    """Catches the base layer's line grid still drawn under the solid floor (Pablo, 2026-12-12: a solid floor instead of
    the grid), or the semi-transparent quad tinting the colour panes."""
    from dataforge.datasets.form_hoi import DRAWN_MODELS, pane_contents, world_contents
    from dataforge.datasets.form_hoi_layers import FLOOR_PATH, GROUND_PATH

    world = world_contents(DRAWN_MODELS)
    assert f"- {GROUND_PATH}" in world and not any(FLOOR_PATH in rule for rule in world)
    for rig in range(4):
        assert {f"- {GROUND_PATH}", f"- {FLOOR_PATH}"} <= set(pane_contents(rig, DRAWN_MODELS))


def test_3d_views_hide_the_viewers_own_grid() -> None:
    """Catches the viewer's default line grid still drawn around and through the semi-transparent floor, in any 3D view
    of any layout (a second 3D view without ``NO_GRID`` too)."""
    from dataforge.datasets.form_hoi import NO_GRID, FormHoiConfig

    assert NO_GRID.visible is not None and not NO_GRID.visible.as_arrow_array().to_pylist()[0]
    dataset = FormHoiConfig().setup()
    for blueprint in (dataset.default_blueprint(), *(layout for _, layout in dataset.extra_blueprints()), dataset.table_blueprint()):
        grids = [view.properties.get("LineGrid3D") for view in spatial3d_views(blueprint)]  # pyrefly: ignore[missing-attribute]
        assert grids and all(grid == NO_GRID for grid in grids)


def spatial3d_views(blueprint: object) -> list[object]:
    """Every 3D view of a blueprint, walking its containers."""
    import rerun.blueprint as rrb

    views: list[object] = []

    def walk(item: object) -> None:
        if isinstance(item, rrb.Spatial3DView):
            views.append(item)
        for child in getattr(item, "contents", None) or []:
            if not isinstance(child, str):
                walk(child)

    walk(getattr(blueprint, "root_container", blueprint))
    return views


def world_view_contents(blueprint: object) -> list[str]:
    """The query rules of a layout's one 3D view."""
    views = spatial3d_views(blueprint)
    assert len(views) == 1
    return list(views[0].contents)  # pyrefly: ignore[missing-attribute]


def test_default_3d_view_draws_the_front_depth_cloud_and_the_floor_quad_only() -> None:
    """Catches the default 3D view without the front camera's depth cloud (Pablo, 2026-12-12), with one of the other three
    (four clouds double the frame time and hide the person from the default eye), or without the floor quad; the
    ``depth cloud`` layout keeps all four."""
    from dataforge import schema
    from dataforge.datasets.form_hoi import DEPTH_CAM, FormHoiConfig
    from dataforge.datasets.form_hoi_layers import FLOOR_PATH, GROUND_PATH

    dataset = FormHoiConfig().setup()
    default = world_view_contents(dataset.default_blueprint())
    excluded_depth = {rig for rig in range(4) if f"- {schema.depth_path(rig, DEPTH_CAM)}" in default}
    assert "+ /world/**" in default and excluded_depth == {1, 2, 3}
    assert f"- {GROUND_PATH}" in default and not any(FLOOR_PATH in rule for rule in default)
    clouds = world_view_contents(dict(dataset.extra_blueprints())["depth cloud"])
    assert not any(rule.startswith("- ") and rule.endswith("/pinhole/depth") for rule in clouds)


def test_a_new_base_layer_draws_no_floor_grid_and_keeps_the_plane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches a second floor: the base layer drew a LineStrips3D grid at /world/gt/ground_plane beside the ``floor`` layer's
    quad. The plane coefficients and the feet-to-plane median must stay on the entity."""
    from conftest import read_back

    from dataforge.datasets import form_hoi_layers
    from dataforge.datasets.form_hoi_source import read_episode
    from dataforge.identity import SequenceIdentity

    episode = read_episode(make_episode(tmp_path))
    monkeypatch.setattr(form_hoi_layers, "log_video_stream", lambda *args, **kwargs: episode.count)
    target: Path = tmp_path / "base.rrd"
    with rr.RecordingStream("dataforge", recording_id="base") as recording:
        recording.save(target)
        form_hoi_layers.write_base(recording, episode, SequenceIdentity("form-hoi", (episode.sequence_id,)))
    table = read_back(target).reader(index=None, contents=form_hoi_layers.GROUND_PATH).to_arrow_table()
    path: str = form_hoi_layers.GROUND_PATH
    assert not any("LineStrips3D" in name for name in table.column_names)
    assert table.column(f"{path}:plane").to_pylist()[0] == list(episode.ground_plane.plane)
    assert table.column(f"{path}:foot_plane_dist_median_m").to_pylist()[0] == [episode.ground_plane.foot_plane_dist_stats.median]


def test_the_floor_layer_is_one_of_the_dataset_layers() -> None:
    """Catches the ``floor`` layer written but not listed, so register would never add it and the 3D views (grid hidden)
    would show no floor at all."""
    from dataforge.datasets.form_hoi import FormHoiDataset
    from dataforge.datasets.form_hoi_layers import FLOOR_LAYER

    assert FLOOR_LAYER in FormHoiDataset.layers


def test_the_eye_is_chosen_by_the_layout_not_by_the_cloud_count() -> None:
    """Catches the eye picked by ``len(cloud_rigs) == 4``: a layout with three clouds got the eye above the ceiling,
    which sees only the ceiling's points; the depth-cloud layout must pass the in-room eye itself."""
    from dataforge.datasets.form_hoi import CLOUD_EYE, DRAWN_MODELS, SCENE_EYE, FormHoiConfig, segment_layout

    def eye(blueprint: object) -> object:
        return spatial3d_views(blueprint)[0].properties["EyeControls3D"]  # pyrefly: ignore[missing-attribute]

    assert eye(segment_layout(DRAWN_MODELS, cloud_rigs=(0, 1, 2))) is SCENE_EYE
    assert eye(segment_layout(DRAWN_MODELS, cloud_rigs=(0, 1, 2), eye=CLOUD_EYE)) is CLOUD_EYE
    assert eye(dict(FormHoiConfig().setup().extra_blueprints())["depth cloud"]) is CLOUD_EYE


def test_soma_only_is_the_default_without_any_depth_cloud() -> None:
    """Catches the named ``soma only`` layout (kept on Pablo's instruction, published on both tiers) dropped, or drawing a
    depth cloud: its one purpose is the cheap view that decodes no depth."""
    from dataforge import schema
    from dataforge.datasets.form_hoi import DEPTH_CAM, FormHoiConfig

    contents = world_view_contents(dict(FormHoiConfig().setup().extra_blueprints())["soma only"])
    assert {f"- {schema.depth_path(rig, DEPTH_CAM)}" for rig in range(4)} <= set(contents)


def test_table_blueprint_excludes_front_masks() -> None:
    """Catches P1-14: card previews scale video to 360x270 without rescaling PNG masks, so the card pane must exclude masks."""
    import rerun.blueprint as rrb

    from dataforge import schema
    from dataforge.datasets.form_hoi import FormHoiConfig

    views: list[rrb.Spatial2DView] = []

    def walk(item: object) -> None:
        if isinstance(item, rrb.Spatial2DView):
            views.append(item)
        for child in getattr(item, "contents", None) or []:
            if not isinstance(child, str):
                walk(child)

    bp = FormHoiConfig().setup().table_blueprint()
    walk(getattr(bp, "root_container", bp))
    assert len(views) == 1
    assert f"- {schema.segmentation_path(0, 0)}/**" in views[0].contents


def test_missing_record_datetime_writes_typed_empty_string(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches P1-7: missing record_datetime must always emit a typed empty string property, independent of worker order."""
    import pyarrow as pa
    import rerun as rr
    import rerun.chunk as rrc
    from test_form_hoi_source import make_episode

    from dataforge.datasets import form_hoi_layers
    from dataforge.datasets.form_hoi_source import read_episode
    from dataforge.identity import SequenceIdentity

    root = make_episode(tmp_path)
    meta = (root / "hoi_metadata.yaml").read_text()
    (root / "hoi_metadata.yaml").write_text("\n".join(line for line in meta.splitlines() if not line.startswith("record_datetime:")))
    episode = read_episode(root)
    monkeypatch.setattr(form_hoi_layers, "log_video_stream", lambda *args, **kwargs: episode.count)
    target = tmp_path / "base.rrd"
    with rr.RecordingStream("test", recording_id="form-hoi__s") as rec:
        rec.save(target, write_footer=True)
        form_hoi_layers.write_base(rec, episode, SequenceIdentity("form-hoi", (episode.sequence_id,)))
    chunks = list(rrc.RrdReader(target).store().stream().filter(content=["/__properties/episode"]).to_chunks())
    batch = chunks[0].to_record_batch()
    assert "record_datetime" in batch.schema.names
    assert batch.schema.field("record_datetime").type == pa.list_(pa.string())
    assert batch.column("record_datetime").to_pylist() == [[""]]


def test_floor_rebuild_succeeds_with_raw_dir_absent_and_checks_collisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both ``form_hoi_floor`` and ``FormHoiDataset.convert`` rebuild a missing ``floor`` layer from ``base`` alone
    when the raw directory is completely absent, and validate concurrent writes on collision."""
    import shutil

    from dataforge import paths
    from dataforge.apis import form_hoi_floor
    from dataforge.datasets import form_hoi_layers, form_hoi_source
    from dataforge.datasets.form_hoi import FormHoiConfig, FormHoiDataset
    from dataforge.identity import SequenceIdentity

    raw_root: Path = tmp_path / "raw"
    out_root: Path = tmp_path / "out"
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(out_root))
    episode_dir: Path = make_episode(raw_root)
    episode = form_hoi_source.read_episode(episode_dir)
    identity: SequenceIdentity = SequenceIdentity("form-hoi", (episode.sequence_id,))
    monkeypatch.setattr(form_hoi_layers, "log_video_stream", lambda *args, **kwargs: episode.count)

    base_path: Path = paths.rrd_path(out_root, layer=paths.BASE_LAYER, identity=identity)
    base_path.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream("dataforge", recording_id=identity.recording_id) as rec:
        rec.save(base_path, write_footer=True)
        form_hoi_layers.write_base(rec, episode, identity)

    # Delete the raw directory completely before any floor rebuild runs.
    shutil.rmtree(raw_root)
    assert not raw_root.exists()

    from dataforge.layer_validation import layer_problem

    # 1. Standalone CLI rebuilds floor from base alone.
    form_hoi_floor.main(form_hoi_floor.Config(dataset=FormHoiConfig(root=raw_root), force=False))
    floor_path: Path = paths.rrd_path(out_root, layer=form_hoi_layers.FLOOR_LAYER, identity=identity)
    assert floor_path.is_file()
    assert layer_problem(floor_path, recording_id=identity.recording_id, spec=form_hoi_layers.FLOOR_SPEC) is None

    # 2. Collision with a valid floor skips cleanly; collision with a wrong recording_id raises.
    ds: FormHoiDataset = FormHoiConfig(root=raw_root).setup()
    assert form_hoi_layers.publish_floor(ds, identity, base_path, floor_path) is False
    bad_floor: Path = tmp_path / "bad_floor.rrd"
    with rr.RecordingStream("dataforge", recording_id="form-hoi__other") as rec:
        rec.save(bad_floor, write_footer=True)
        form_hoi_layers.write_floor(rec, base_path)
    with pytest.raises(RuntimeError, match="concurrent write left invalid floor"):
        form_hoi_layers.publish_floor(ds, identity, base_path, bad_floor)

    # 3. FormHoiDataset.convert skips read_episode when only floor is pending (raw dir absent).
    floor_path.unlink()
    for layer in ds.layers:
        if layer in (paths.BASE_LAYER, form_hoi_layers.FLOOR_LAYER, "soma"):
            continue
        other: Path = paths.rrd_path(out_root, layer=layer, identity=identity)
        other.parent.mkdir(parents=True, exist_ok=True)
        other.write_bytes(b"existing")
    ds.convert(identity, raw_root / episode.sequence_id, force=False)
    assert floor_path.is_file()
    assert layer_problem(floor_path, recording_id=identity.recording_id, spec=form_hoi_layers.FLOOR_SPEC) is None
