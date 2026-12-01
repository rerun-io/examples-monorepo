"""The shared exo/ego layout every multi-camera dataset's default blueprint is built from."""

from __future__ import annotations

import ast
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import cast

import pytest
import rerun.blueprint as rrb
from conftest import eye_vector

from dataforge import blueprints, schema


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


def dataset_blueprints(tmp_path: Path) -> Iterator[tuple[str, rrb.Blueprint]]:
    """Every registered dataset's default segment blueprint and table card; wildcap derives its default from a capture."""
    from dataclasses import replace

    from dataforge.datasets.registry import dataset_defaults
    from dataforge.datasets.wildcap import WildcapConfig

    (tmp_path / "capture/exo").mkdir(parents=True)
    (tmp_path / "capture/exo/cam.mp4").write_bytes(b"")
    for name, config in sorted(dataset_defaults.items()):
        built = (replace(config, root=tmp_path) if isinstance(config, WildcapConfig) else config).setup()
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
