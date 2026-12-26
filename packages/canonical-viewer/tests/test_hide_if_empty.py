"""A view that opts in to `HideIfEmpty` gets no tile while the open recording has nothing for it to show.

One blueprint holds four camera views; each recording logs some of the cameras. A view has a tile when the viewer can
screenshot it.
"""

import time
from pathlib import Path

import numpy as np
import pytest
import rerun as rr
import rerun.blueprint as rrb
from jaxtyping import UInt8
from rerun import Viewer

from canonical_viewer.pixels import capture, spawn_viewer

pytestmark = pytest.mark.integration

APPLICATION_ID: str = "canonical-viewer-hide-if-empty"
SLOTS: int = 4


def write_take(path: Path, cameras: int) -> str:
    """Save a recording with one gradient image per camera, plus an entity no camera view includes."""
    image: UInt8[np.ndarray, "h w 3"] = np.zeros((60, 80, 3), dtype=np.uint8)
    image[:, :, 1] = np.linspace(0, 255, 80, dtype=np.uint8)[None, :]
    with rr.RecordingStream(APPLICATION_ID, recording_id=path.stem) as recording:
        recording.save(path)
        recording.log("/notes", rr.TextDocument("synthetic"), static=True)
        for camera in range(cameras):
            recording.log(f"/cam_{camera}", rr.Image(image), static=True)
    return str(path)


def write_blueprint(path: Path, *, hide_if_empty: bool) -> tuple[str, list[rrb.View]]:
    """Save a row of four camera views as a blueprint file; return its path and the views."""
    views: list[rrb.View] = [rrb.Spatial2DView(origin=f"/cam_{slot}", name=f"cam {slot}") for slot in range(SLOTS)]
    if hide_if_empty:
        for view in views:
            view.properties["HideIfEmpty"] = rr.DynamicArchetype("HideIfEmpty", components={"enabled": [True]})
    rrb.Blueprint(rrb.Horizontal(*views), auto_views=False, auto_layout=False, collapse_panels=True).save(APPLICATION_ID, path)
    return str(path), views


def has_tile(viewer: Viewer, view: rrb.View, path: Path) -> bool:
    try:
        viewer.save_screenshot(str(path), view_id=view.id)
    except ConnectionError as error:
        if "not found" not in str(error):
            raise
        return False
    return True


def assert_tiles(viewer: Viewer, views: list[rrb.View], expected: list[int], path: Path, timeout_s: float = 15.0) -> None:
    """Wait until exactly the expected slots have a tile, in two reads in a row."""
    deadline: float = time.monotonic() + timeout_s
    settled: int = 0
    while settled < 2:
        shown: list[int] = [slot for slot, view in enumerate(views) if has_tile(viewer, view, path)]
        settled = settled + 1 if shown == expected else 0
        assert settled or time.monotonic() < deadline, f"tiles {shown}, expected {expected}"
        time.sleep(0.1)


def test_only_opted_in_views_lose_their_tile(canonical_viewer: Path, tmp_path: Path) -> None:
    take: str = write_take(tmp_path / "two.rrd", cameras=2)
    widths: dict[bool, int] = {}
    for hide_if_empty, expected in ((True, [0, 1]), (False, [0, 1, 2, 3])):
        blueprint, views = write_blueprint(tmp_path / f"{hide_if_empty}.rbl", hide_if_empty=hide_if_empty)
        with spawn_viewer(canonical_viewer, tmp_path / f"{hide_if_empty}-state") as viewer:
            viewer.open(blueprint, navigate=False)
            viewer.open(take)
            assert_tiles(viewer, views, expected, tmp_path / "tile.png")
            widths[hide_if_empty] = capture(viewer, views[0], tmp_path / "tile.png").shape[1]
    assert widths[True] > 1.9 * widths[False], f"the two tiles left do not fill the row: {widths}"


def test_one_blueprint_follows_each_recording(canonical_viewer: Path, tmp_path: Path) -> None:
    """Switching recordings changes the tiles, never the blueprint: a maximized view that is empty here is maximized again
    where it has data."""
    takes: dict[int, str] = {cameras: write_take(tmp_path / f"take-{cameras}.rrd", cameras) for cameras in (4, 2, 0)}
    blueprint, views = write_blueprint(tmp_path / "layout.rbl", hide_if_empty=True)
    with spawn_viewer(canonical_viewer, tmp_path / "state") as viewer:
        viewer.open(blueprint, navigate=False)
        for cameras in (4, 2, 0, 4):
            viewer.open(takes[cameras])
            assert_tiles(viewer, views, list(range(cameras)), tmp_path / "tile.png")

        viewer.set_blueprint({"/viewport": {"ViewportBlueprint": {"maximized": str(views[3].id)}}}, of="recording", mode="partial")
        for cameras, expected in ((4, [3]), (2, [0, 1]), (0, []), (4, [3])):
            viewer.open(takes[cameras])
            assert_tiles(viewer, views, expected, tmp_path / "tile.png")
        assert all(view.visible for view in viewer.get_state().views), "a hidden tile was saved to the blueprint"
