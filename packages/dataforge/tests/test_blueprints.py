"""The shared exo/ego layout every multi-camera dataset's default blueprint is built from."""

from __future__ import annotations

import ast
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest
import rerun.blueprint as rrb
from conftest import content_rules, eye_vector

from dataforge import blueprints, schema
from dataforge.writing import blueprint_views

if TYPE_CHECKING:
    from dataforge.datasets.base import DataforgeDataset


def panes(rig: int, count: int) -> list[rrb.Spatial2DView]:
    return [blueprints.camera_view(schema.cam_path(rig, cam).removeprefix("/world/"), rig, cam) for cam in range(count)]


def world_view() -> rrb.Spatial3DView:
    return rrb.Spatial3DView(name="3D", origin="/world")


def children(node: object, kind: type[rrb.Container]) -> list[rrb.Container | rrb.View]:
    """A container's children, after checking it is the expected container kind."""
    assert isinstance(node, kind), node
    return list(cast("Iterable[rrb.Container | rrb.View]", node.contents))


def test_exo_strip_under_the_3d_view_and_ego_column() -> None:
    world: rrb.Spatial3DView = world_view()
    ego: list[rrb.Spatial2DView] = panes(8, 4)
    exo: list[rrb.Spatial2DView] = panes(0, 8)
    root = blueprints.exoego_blueprint(world, ego_panes=ego, exo_panes=exo).root_container
    assert isinstance(root, rrb.Vertical) and root.row_shares == list(blueprints.EXOEGO_SHARES)
    top, strip = children(root, rrb.Vertical)
    assert isinstance(top, rrb.Horizontal) and top.column_shares == list(blueprints.EXOEGO_SHARES)
    scene, column = children(top, rrb.Horizontal)
    assert scene is world
    assert children(column, rrb.Vertical) == ego
    assert children(strip, rrb.Horizontal) == exo


def test_instruction_sits_under_the_3d_view() -> None:
    world: rrb.Spatial3DView = world_view()
    instruction = rrb.TextDocumentView(name="Instruction", origin=schema.instruction_path())
    root = blueprints.exoego_blueprint(world, ego_panes=panes(1, 2), exo_panes=panes(0, 8), instruction=instruction).root_container
    top_left = children(children(root, rrb.Vertical)[0], rrb.Horizontal)[0]
    assert isinstance(top_left, rrb.Vertical) and top_left.row_shares == list(blueprints.INSTRUCTION_SHARES)
    assert children(top_left, rrb.Vertical) == [world, instruction]


@pytest.mark.parametrize(("count", "tabs"), [(9, None), (10, [9, 1]), (32, [9, 9, 9, 5])])
def test_exo_overflow_fills_tabs_in_order(count: int, tabs: list[int] | None) -> None:
    exo: list[rrb.Spatial2DView] = panes(0, count)
    strip = children(blueprints.exoego_blueprint(world_view(), ego_panes=[], exo_panes=exo).root_container, rrb.Vertical)[1]
    if tabs is None:
        assert children(strip, rrb.Horizontal) == exo
        return
    pages: list[list[rrb.Container | rrb.View]] = [children(page, rrb.Horizontal) for page in children(strip, rrb.Tabs)]
    assert [len(page) for page in pages] == tabs
    assert [pane for page in pages for pane in page] == exo
    second = children(strip, rrb.Tabs)[1]
    assert isinstance(second, rrb.Horizontal)
    assert second.name == (exo[9].name if tabs[1] == 1 else f"{exo[9].name} – {exo[17].name}")


def test_ego_only_rig_has_no_exo_strip() -> None:
    world: rrb.Spatial3DView = world_view()
    ego: list[rrb.Spatial2DView] = panes(0, 4)
    scene, column = children(blueprints.exoego_blueprint(world, ego_panes=ego, exo_panes=[]).root_container, rrb.Horizontal)
    assert scene is world
    assert children(column, rrb.Vertical) == ego


def test_video_exclusions_drop_each_slot_in_order() -> None:
    slots: list[tuple[int, int]] = [(0, 0), (8, 1)]
    assert blueprints.video_exclusions(slots) == [f"- {schema.video_path(0, 0)}/**", f"- {schema.video_path(8, 1)}/**"]


def test_table_card_puts_the_scene_beside_its_one_pane() -> None:
    world: rrb.Spatial3DView = world_view()
    (pane,) = panes(0, 1)
    card: rrb.Blueprint = blueprints.exoego_table_blueprint(world, pane)
    assert children(card.root_container, rrb.Horizontal) == [world, pane]
    assert card.collapse_panels


def test_headset_eye_sits_behind_above_and_right_and_aims_below_ahead() -> None:
    """With forward +z and up -y (a camera frame), right is +x: 0.4 m back, 0.45 m up, 0.15 m right; aim 0.5 m ahead, 0.4 m down."""
    eye: rrb.EyeControls3D = blueprints.headset_eye_controls((0.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    assert eye_vector(eye.position) == pytest.approx([0.15, -0.45, -0.4], abs=1e-6)
    assert eye_vector(eye.look_target) == pytest.approx([0.0, 0.4, 0.5], abs=1e-6)
    assert eye_vector(eye.eye_up) == pytest.approx([0.0, -1.0, 0.0], abs=1e-6)


def test_imu_plots_are_one_imu_s_gyroscope_and_accelerometer_panes() -> None:
    gyro, accel = blueprints.imu_plots(2, 1)
    assert (gyro.name, gyro.origin, gyro.contents) == ("Gyroscope", schema.imu_path(2, 1), schema.gyro_path(2, 1))
    assert (accel.name, accel.origin, accel.contents) == ("Accelerometer", schema.imu_path(2, 1), schema.accel_path(2, 1))


# ── the time panel ────────────────────────────────────────────────────────


def datasets(tmp_path: Path) -> Iterator[tuple[str, DataforgeDataset]]:
    """Every registered dataset, set up; wildcap derives its default blueprint from a capture, so it gets one."""
    from dataclasses import replace

    from dataforge.datasets.registry import dataset_defaults
    from dataforge.datasets.wildcap import WildcapConfig

    (tmp_path / "capture/exo").mkdir(parents=True, exist_ok=True)
    (tmp_path / "capture/exo/cam.mp4").write_bytes(b"")
    for name, config in sorted(dataset_defaults.items()):
        yield name, (replace(config, root=tmp_path) if isinstance(config, WildcapConfig) else config).setup()


def dataset_blueprints(tmp_path: Path) -> Iterator[tuple[str, rrb.Blueprint]]:
    """Every registered dataset's default segment blueprint and table card."""
    for name, built in datasets(tmp_path):
        yield f"{name} default", built.default_blueprint()
        yield f"{name} table", built.table_blueprint()


def test_every_dataset_blueprint_shows_the_time_panel_collapsed(tmp_path: Path) -> None:
    """Collapsed: the timeline bar without the streams tree. An explicit TimePanel is not collapsed by ``collapse_panels``."""
    states: dict[str, object] = {name: getattr(getattr(blueprint, "time_panel", None), "state", None) for name, blueprint in dataset_blueprints(tmp_path)}
    assert {name: state for name, state in states.items() if str(state) != "collapsed"} == {}


def test_every_blueprint_in_dataforge_takes_its_time_panel_from_the_one_helper() -> None:
    """A blueprint built anywhere in the package (per-recording ones too) passes ``blueprints.time_panel()``, and nothing
    else constructs a TimePanel: the rule holds for a dataset that does not exist yet."""
    package: Path = Path(blueprints.__file__).parent
    offenders: list[str] = []
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            called: str = ast.unparse(node.func)
            where: str = f"{path.relative_to(package)}:{node.lineno}"
            if called.endswith("TimePanel") and not (path.name == "blueprints.py" and where in helper_lines(path)):
                offenders.append(f"{where} constructs {called}")
            if called in ("rrb.Blueprint", "Blueprint") and not any(isinstance(arg, ast.Call) and ast.unparse(arg.func).endswith("time_panel") for arg in node.args):
                offenders.append(f"{where} builds a Blueprint without time_panel()")
    assert offenders == []


def helper_lines(path: Path) -> set[str]:
    """``blueprints.py:<line>`` of every call inside ``time_panel`` itself."""
    tree: ast.Module = ast.parse(path.read_text())
    helper: ast.FunctionDef = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "time_panel")
    return {f"{path.name}:{node.lineno}" for node in ast.walk(helper) if isinstance(node, ast.Call)}


# ── rig datasets: the chase eye and the trail windows (trails plan, decided 2026-12-01) ──


def window_s(override: object) -> float:
    """Start of the cursor-relative window in an override list, in seconds before the cursor."""
    ranges = next(o for o in cast("list[object]", override) if isinstance(o, rrb.VisibleTimeRanges))
    assert ranges.ranges is not None
    return -ranges.ranges.as_arrow_array().to_pylist()[0]["range"]["start"] / 1e9


def tracked(view: rrb.Spatial3DView) -> str:
    eye: object = view.properties["EyeControls3D"]
    assert isinstance(eye, rrb.EyeControls3D) and eye.tracking_entity is not None
    return eye.tracking_entity.as_arrow_array().to_pylist()[0]


CHASE: blueprints.ChaseEye = blueprints.ChaseEye(world_up="+z", distance_m=4.0)


def test_rig_card_is_a_world_chase_view_with_a_4_s_trail_and_no_whole_path() -> None:
    card: rrb.Blueprint = blueprints.table_blueprint(2, rig=0, run_source="gt", chase=CHASE, front_pane=blueprints.camera_view("cam0", 0, 0))
    view, _ = children(card.root_container, rrb.Horizontal)
    assert isinstance(view, rrb.Spatial3DView) and view.origin == "/"
    assert f"- {schema.trajectory_path('gt')}/**" in content_rules(view)
    assert window_s(view.visualizer_overrides[schema.trail_path("gt")]) == pytest.approx(4.0)
    assert tracked(view) == schema.trail_path("gt")
    assert "LineGrid3D" in view.properties


def test_rig_segment_has_an_overview_over_a_5_s_chase_view() -> None:
    layout: rrb.Blueprint = blueprints.rig_blueprint([blueprints.camera_view("cam0", 0, 0)], rig=0, run_source="gt", chase=CHASE, plots=[])
    views: dict[str, rrb.Spatial3DView] = {str(v.name): v for v in children(children(children(layout.root_container, rrb.Vertical)[0], rrb.Horizontal)[0], rrb.Vertical)}  # type: ignore[union-attr]
    overview, now = views["Overview"], views["Now"]
    assert window_s(overview.visualizer_overrides[schema.trail_path("gt")]) == pytest.approx(10.0)
    assert schema.trajectory_path("gt") in overview.visualizer_overrides, "the whole path drawn thin and dim"
    assert now.origin == "/" and tracked(now) == schema.trail_path("gt")
    assert window_s(now.visualizer_overrides[schema.trail_path("gt")]) == pytest.approx(5.0)
    assert f"- {schema.trajectory_path('gt')}/**" in content_rules(now)


RIG_PANES: list[rrb.Spatial2DView] = [blueprints.camera_view(f"cam{cam}", 0, cam) for cam in range(4)]
"""A four-camera rig for the screen-shape layouts."""
RIG_PLOTS: list[rrb.TimeSeriesView] = [rrb.TimeSeriesView(name=name, origin=f"/{name}") for name in ("Gyroscope", "Accelerometer")]


def shaped(shape: blueprints.ScreenShape) -> rrb.Blueprint:
    return blueprints.rig_blueprint(RIG_PANES, rig=0, run_source="gt", chase=CHASE, plots=RIG_PLOTS, shape=shape)


def tree(container: object) -> object:
    """A container tree as nested (kind, name) pairs, for comparing two layouts' arrangement and views."""
    if isinstance(container, rrb.Container):
        return (type(container).__name__, [tree(child) for child in container.contents])
    assert isinstance(container, rrb.View)
    return (container.class_identifier, str(container.name), str(container.origin), content_rules(container))


@pytest.mark.parametrize("shape", list(blueprints.ScreenShape))
def test_every_screen_shape_shows_the_same_cameras_and_plots(shape: blueprints.ScreenShape) -> None:
    """A shape rearranges the desktop layout's camera panes and plots; it never drops or adds one."""
    desktop: list[rrb.View] = blueprint_views(shaped(blueprints.ScreenShape.DESKTOP))
    views: list[rrb.View] = blueprint_views(shaped(shape))
    for kind in ("2D", "TimeSeries"):
        assert sorted(str(v.origin) for v in views if v.class_identifier == kind) == sorted(str(v.origin) for v in desktop if v.class_identifier == kind)


def test_desktop_is_the_default_and_a_landscape_tablet_gets_the_same_layout() -> None:
    default: rrb.Blueprint = blueprints.rig_blueprint(RIG_PANES, rig=0, run_source="gt", chase=CHASE, plots=RIG_PLOTS)
    assert tree(default.root_container) == tree(shaped(blueprints.ScreenShape.DESKTOP).root_container)
    assert tree(shaped(blueprints.ScreenShape.TABLET_LANDSCAPE).root_container) == tree(default.root_container)


@pytest.mark.parametrize("shape", [blueprints.ScreenShape.TABLET_PORTRAIT, blueprints.ScreenShape.PHONE_PORTRAIT, blueprints.ScreenShape.PHONE_LANDSCAPE])
def test_smaller_shapes_keep_the_desktop_now_view_without_the_frustum_videos(shape: blueprints.ScreenShape) -> None:
    """Only the shown camera panes decode video; otherwise Now is the desktop's Now (one builder, no drift)."""
    desktop_now: rrb.View = next(v for v in blueprint_views(shaped(blueprints.ScreenShape.DESKTOP)) if v.name == "Now")
    views: list[rrb.View] = blueprint_views(shaped(shape))
    assert [v.name for v in views if v.class_identifier == "3D"] == ["Now"]
    now: rrb.View = next(v for v in views if v.name == "Now")
    videos: list[str] = blueprints.video_exclusions((0, cam) for cam in range(len(RIG_PANES)))
    assert [rule for rule in content_rules(now) if rule not in videos] == content_rules(desktop_now)
    assert set(videos) <= set(content_rules(now))
    assert now.visualizer_overrides == desktop_now.visualizer_overrides


def test_a_portrait_tablet_stacks_now_over_the_camera_grid_over_the_plots() -> None:
    now, grid, plots = children(shaped(blueprints.ScreenShape.TABLET_PORTRAIT).root_container, rrb.Vertical)
    assert isinstance(now, rrb.Spatial3DView) and isinstance(grid, rrb.Grid) and isinstance(plots, rrb.Horizontal)
    assert len(list(grid.contents)) == len(RIG_PANES) and len(list(plots.contents)) == len(RIG_PLOTS)


def test_a_portrait_phone_stacks_now_the_first_camera_and_tabs_of_the_rest() -> None:
    now, camera, tabs = children(shaped(blueprints.ScreenShape.PHONE_PORTRAIT).root_container, rrb.Vertical)
    assert isinstance(now, rrb.Spatial3DView) and camera is RIG_PANES[0]
    assert isinstance(tabs, rrb.Tabs) and list(tabs.contents) == [*RIG_PANES[1:], *RIG_PLOTS]


def test_a_landscape_phone_puts_now_beside_the_first_camera_over_tabs_of_the_rest() -> None:
    now, column = children(shaped(blueprints.ScreenShape.PHONE_LANDSCAPE).root_container, rrb.Horizontal)
    assert isinstance(now, rrb.Spatial3DView)
    camera, tabs = children(column, rrb.Vertical)
    assert camera is RIG_PANES[0] and isinstance(tabs, rrb.Tabs) and list(tabs.contents) == [*RIG_PANES[1:], *RIG_PLOTS]


def test_the_ios_selector_names_every_screen_shape_the_same_way() -> None:
    """The variant files are ``<app>-<shape>.rbl``: the apps' selector (``scripts/ios/ScreenShape.swift``) must spell each
    shape as this enum does, or the page asks for a file the build never wrote. A parse: the contract is the raw values."""
    swift: str = (Path(__file__).resolve().parents[3] / "scripts/ios/ScreenShape.swift").read_text()
    assert re.findall(r'^\s*case \w+ = "([^"]+)"', swift, flags=re.MULTILINE) == [shape.value for shape in blueprints.ScreenShape]


def test_a_follow_chase_roots_now_at_the_level_follow_frame() -> None:
    """A handheld scan turns more than it walks: Now rides ``schema.follow_path`` (yaw with the camera, no roll or pitch)
    and keeps drawing the whole world; the ground grid would lie on the follow frame's plane, not the floor, so it goes."""
    follow: blueprints.FollowChase = blueprints.FollowChase("+z", back_m=0.5, up_m=0.3, ahead_m=1.0)
    layout: rrb.Blueprint = blueprints.rig_blueprint([blueprints.camera_view("cam0", 0, 0)], rig=0, run_source="rig_00", chase=follow, plots=[])
    views: dict[str, rrb.Spatial3DView] = {str(v.name): v for v in children(children(children(layout.root_container, rrb.Vertical)[0], rrb.Horizontal)[0], rrb.Vertical)}  # type: ignore[union-attr]
    now: rrb.Spatial3DView = views["Now"]
    assert now.origin == schema.follow_path("rig_00")
    assert content_rules(now)[0] == "/**", "the world, not the follow frame's empty subtree"
    assert f"- {schema.trajectory_path('rig_00')}/**" in content_rules(now)
    assert window_s(now.visualizer_overrides[schema.trail_path("rig_00")]) == pytest.approx(5.0)
    assert views["Overview"].origin == "/" and "LineGrid3D" in views["Overview"].properties, "the Overview keeps the world grid"


def test_a_follow_chase_eye_sits_behind_above_and_aims_along_the_follow_frames_heading() -> None:
    """The follow frame's x is the heading and z the world's up (``simplecv.rerun_follow_frame``): the eye sits at -x, +z
    and aims at +x, so the view looks where the camera looks."""
    eye: rrb.EyeControls3D = blueprints.FollowChase("+z", back_m=0.5, up_m=0.3, ahead_m=1.0).eye
    assert eye_vector(eye.position) == pytest.approx([-0.5, 0.0, 0.3])
    assert eye_vector(eye.look_target) == pytest.approx([1.0, 0.0, 0.0])
    assert eye_vector(eye.eye_up) == pytest.approx([0.0, 0.0, 1.0])


def test_insta360_follow_views_keep_their_eye_through_the_shared_follow_chase() -> None:
    from dataforge.datasets import insta360_blueprint

    eye: rrb.EyeControls3D = insta360_blueprint.FOLLOW.eye
    assert eye_vector(eye.position) == pytest.approx([-2.5, -1.1, 1.1])
    assert eye_vector(eye.look_target) == pytest.approx([1.0, 0.0, -0.4])
    view: rrb.Spatial3DView = insta360_blueprint.follow("f", ["/world/**"], {}, schema.SLAM_RS_SOURCE)
    assert view.origin == schema.follow_path(schema.SLAM_RS_SOURCE)


def test_arkitscenes_chase_views_follow_the_ipad() -> None:
    from dataforge.datasets import arkitscenes_blueprint

    for layout in (arkitscenes_blueprint.capture_layout(portrait=None), arkitscenes_blueprint.gauss_surf_layout(portrait=True)):
        (now,) = [v for v in iter_views(layout.root_container) if isinstance(v, rrb.Spatial3DView) and v.name == "Now"]
        assert now.origin == schema.follow_path(arkitscenes_blueprint.RUN_SOURCE)


def iter_views(node: object) -> Iterator[object]:
    yield node
    if isinstance(node, rrb.Container):
        for child in node.contents:  # type: ignore[union-attr]
            yield from iter_views(child)


@pytest.mark.parametrize(("up", "direction"), [("+z", [0.0, -1.0, 0.6]), ("+y", [0.0, 0.6, 1.0]), ("-y", [0.0, -0.6, 1.0])])
def test_chase_eye_sits_behind_and_above_in_the_world(up: blueprints.WorldUpAxis, direction: list[float]) -> None:
    """From behind (a horizontal world axis) and 0.6 of that above; the viewer sets the distance from the trail's size."""
    eye: rrb.EyeControls3D = blueprints.chase_eye_controls(blueprints.ChaseEye(world_up=up, distance_m=2.0), "gt")
    assert eye_vector(eye.position) == pytest.approx([2.0 * d for d in direction], abs=1e-5)


def test_head_trails_reach_every_3d_view_and_the_whole_path_is_optional() -> None:
    """A worn dataset's views get its moving rigs' trails through a window; a card, or a dataset that ships its own path of
    the same poses (Gen-HumanEgo's VIO), drops the derived whole path."""
    def layout() -> rrb.Blueprint:
        scene: rrb.Spatial3DView = rrb.Spatial3DView(
            name="3D", origin="/world", contents=["$origin/**"], overrides={"/world/rig_00": rrb.EntityBehavior(visible=True)},
            eye_controls=blueprints.headset_eye_controls((0.0, 0.0, 1.0), (0.0, -1.0, 0.0)),
        )
        return rrb.Blueprint(rrb.Horizontal(scene, blueprints.camera_view("cam", 0, 0)), blueprints.time_panel())

    card: rrb.Blueprint = blueprints.with_head_trails(layout(), (0, 8), blueprints.CARD_TRAIL_S, whole_path=False)
    view, _ = children(card.root_container, rrb.Horizontal)
    assert isinstance(view, rrb.Spatial3DView)
    assert window_s(view.visualizer_overrides[schema.trail_path("rig_08")]) == pytest.approx(4.0)
    assert "/world/rig_00" in view.visualizer_overrides, "the view's own overrides stay"
    assert f"- {schema.trajectory_path('rig_00')}/**" in content_rules(view)

    eye: object = view.properties["EyeControls3D"]
    assert isinstance(eye, rrb.EyeControls3D) and eye.position is not None
    assert not eye.position.as_arrow_array().type.value_field.nullable, "the eye keeps the encoding the viewer validates"

    segment: rrb.Blueprint = blueprints.with_head_trails(layout(), (0,), blueprints.TRAIL_WINDOW_S, whole_path=True)
    view, _ = children(segment.root_container, rrb.Horizontal)
    assert isinstance(view, rrb.Spatial3DView)
    assert window_s(view.visualizer_overrides[schema.trail_path("rig_00")]) == pytest.approx(10.0)
    assert schema.trajectory_path("rig_00") in view.visualizer_overrides, "the whole path drawn thin and dim"
    assert f"- {schema.trajectory_path('rig_00')}/**" not in content_rules(view)

    own_path: rrb.Blueprint = blueprints.with_head_trails(layout(), (0,), blueprints.TRAIL_WINDOW_S, whole_path=False)
    view, _ = children(own_path.root_container, rrb.Horizontal)
    assert isinstance(view, rrb.Spatial3DView)
    assert f"- {schema.trajectory_path('rig_00')}/**" in content_rules(view)
    assert schema.trajectory_path("rig_00") not in view.visualizer_overrides


def test_a_y_up_world_draws_its_ground_grid_on_z_x() -> None:
    """MSD's worlds are y-up: the default x-y grid stood as a wall at the horizon."""
    grid = blueprints.ground_grid(blueprints.ChaseEye(world_up="+y", distance_m=1.0))
    assert grid.plane is not None and grid.plane.as_arrow_array().to_pylist() == [[0.0, 1.0, 0.0, 0.0]]


@pytest.mark.parametrize(("up", "floor_m", "plane"), [("+y", -2.8, [0.0, 1.0, 0.0, -2.8]), ("-z", 1.5, [0.0, 0.0, -1.0, 1.5])])
def test_the_ground_grid_sits_at_the_floor_height_along_world_up(up: blueprints.WorldUpAxis, floor_m: float, plane: list[float]) -> None:
    """MSD's origin sits above the headset: a grid through the origin drew as a ceiling."""
    grid = blueprints.ground_grid(blueprints.ChaseEye(world_up=up, distance_m=1.0, floor_m=floor_m))
    assert grid.plane is not None and grid.plane.as_arrow_array().to_pylist() == [pytest.approx(plane)]


# ── the preview layer stays in its card ───────────────────────────────────


def selects(rules: list[str], entity: str) -> bool:
    """Whether a view with these content rules shows ``entity``: the most specific matching rule wins, as in the viewer
    (a longer path beats a shorter one; at one path, an exact rule beats a ``/**`` one)."""
    matches: list[tuple[int, bool, bool]] = []
    for rule in rules:
        excluded: bool = rule.startswith("- ")
        path: str = rule.removeprefix("- ").removeprefix("+ ").replace("//", "/")
        subtree: bool = path.endswith("/**")
        root: str = path.removesuffix("/**").rstrip("/") or "/"
        hit: bool = entity == root or (subtree and (root == "/" or entity.startswith(root + "/")))
        if hit:
            matches.append((len(root), not subtree, not excluded))
    return bool(matches) and max(matches)[2]


def test_no_segment_view_shows_the_preview_layer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preview content is for the table card only (Pablo, 2026-12-02). The layer copies the card's scene under /preview
    without the rig pose, so a segment view that selects it draws a second, static rig (dataforge-msd-odyssey). Checked on
    the segment layout ``dataforge-register`` publishes for every dataset, over every view kind, with the time panel."""
    from rerun.catalog import DatasetEntry

    from dataforge import preview
    from dataforge.datasets.base import DataforgeDataset
    from dataforge.registration import published_layouts
    from dataforge.writing import blueprint_views, view_rules

    copied: list[str] = [preview.PREFIX, preview.preview_path(schema.rig_path(0)), preview.VIDEO, preview.preview_path("/world/anything")]
    reaching: list[str] = []
    timelines: dict[str, object] = {}
    for name, dataset in datasets(tmp_path):
        # The datasets that read the catalog for their layout get their fixed default; the rest is register's own path.
        for overriding in type(dataset).__mro__[:-1]:
            if "catalog_blueprints" in vars(overriding) and overriding is not DataforgeDataset:
                monkeypatch.setattr(overriding, "catalog_blueprints", DataforgeDataset.catalog_blueprints)
        segment, _ = published_layouts(DatasetEntry.__new__(DatasetEntry), dataset)
        reaching += [f"{name}: {view.name} ({type(view).__name__})" for view in blueprint_views(segment) if any(selects(view_rules(view), path) for path in copied)]
        timelines[name] = getattr(getattr(segment, "time_panel", None), "timeline", None)
    assert reaching == []
    assert [name for name, timeline in timelines.items() if schema.PREVIEW_TIMELINE in str(timeline)] == []


def test_the_preview_card_still_shows_the_preview_layer() -> None:
    from dataforge import preview
    from dataforge.writing import blueprint_views, view_rules

    card: rrb.Blueprint = preview.preview_card(blueprints.table_blueprint(2, rig=0, run_source="gt", chase=CHASE, front_pane=blueprints.camera_view("cam0", 0, 0)))
    scene, pane = blueprint_views(card)
    assert selects(view_rules(scene), preview.preview_path(schema.rig_path(0)))
    assert selects(view_rules(pane), preview.VIDEO)


def test_exoego_more_strips_become_named_tabs_of_the_camera_row() -> None:
    import rerun.blueprint as rrb

    from dataforge.blueprints import camera_view, exoego_blueprint

    world = rrb.Tabs(rrb.Spatial3DView(name="scene"), rrb.Spatial3DView(name="clouds"))
    cameras = [camera_view(f"cam {rig}", rig, 0) for rig in range(3)]
    depth = [camera_view(f"depth {rig}", rig, 0, visual_bounds=rrb.VisualBounds2D(x_range=[0.0, 64.0], y_range=[0.0, 48.0])) for rig in range(3)]
    layout = exoego_blueprint(world, ego_panes=[camera_view("ego", 8, 0)], exo_panes=cameras, exo_name="Colour", more_strips=[("Depth", depth)])
    top, strips = list(layout.root_container.contents)
    assert isinstance(strips, rrb.Tabs) and [str(tab.name) for tab in strips.contents] == ["Colour", "Depth"]
    assert all(isinstance(tab, rrb.Horizontal) and len(list(tab.contents)) == 3 for tab in strips.contents)
    assert isinstance(top, rrb.Horizontal) and list(top.contents)[0] is world, "the world tabs fill the top left"


def test_exoego_more_strips_page_each_strip_like_the_camera_row() -> None:
    import rerun.blueprint as rrb

    from dataforge.blueprints import camera_view, exoego_blueprint

    cameras = [camera_view(f"cam {rig}", rig, 0) for rig in range(3)]
    depth = [camera_view(f"depth {rig}", rig, 0) for rig in range(3)]
    layout = exoego_blueprint(rrb.Spatial3DView(name="scene"), ego_panes=[], exo_panes=cameras, per_tab=2, exo_name="Colour", more_strips=[("Depth", depth)])
    strips = list(layout.root_container.contents)[1]
    assert isinstance(strips, rrb.Tabs)
    tabs = [tab for tab in strips.contents if isinstance(tab, rrb.Horizontal)]
    assert [(str(tab.name), len(list(tab.contents))) for tab in tabs] == [("Colour 1/2", 2), ("Colour 2/2", 1), ("Depth 1/2", 2), ("Depth 2/2", 1)]
