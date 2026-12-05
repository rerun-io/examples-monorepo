"""``dataforge-view``: a recording is opened as all of its layers, not just its base one.

The rrds here are empty files. What is under test is which paths the verb hands
to the viewer, and ``log_file_from_path`` is the seam that says so.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import rerun as rr
from simplecv.rerun_log_utils import RerunTyroConfig

from dataforge import paths
from dataforge.apis import view
from dataforge.apis.view import Config
from dataforge.datasets.msd import MsdConfig
from dataforge.datasets.show3d import Show3dConfig
from dataforge.identity import SequenceIdentity

IDENTITY: SequenceIdentity = SequenceIdentity(dataset="msd-index", parts=("MIO_others", "MIO09_short_1_updown"))
"""A two-part sequence key, so the verb really has to rebuild the identity from the filename."""


@pytest.fixture
def opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Point the output root at ``tmp_path`` and collect what the viewer is handed."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    loaded: list[Path] = []
    monkeypatch.setattr(rr, "log_file_from_path", loaded.append)
    return loaded


def write_layer(layer: str) -> Path:
    """Put an empty rrd of ``IDENTITY`` in one layer directory."""
    target: Path = paths.rrd_path(paths.output_root(), layer=layer, identity=IDENTITY)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()
    return target


def view_index() -> None:
    """Run the verb over the msd-index dataset, without spawning a viewer."""
    view.main(Config(rr_config=RerunTyroConfig(headless=True), dataset=MsdConfig(device="index")))


def test_every_layer_of_the_selected_recording_is_opened(opened: list[Path]) -> None:
    """The layers share a recording id, so handing the viewer all of them merges them."""
    base_target: Path = write_layer(paths.BASE_LAYER)
    gt_target: Path = write_layer(paths.GT_LAYER)

    view_index()

    assert opened == [base_target, gt_target]


def test_a_dropped_layer_is_not_opened(opened: list[Path]) -> None:
    """``drop_layer`` leaves a tombstone as the layer's current version; the viewer gets the live layers only."""
    base_target: Path = write_layer(paths.BASE_LAYER)
    paths.drop_layer(write_layer(paths.GT_LAYER), stamp="20260101-000000")

    view_index()

    assert opened == [base_target]


def test_a_recording_with_no_derived_layer_opens_its_base_alone(opened: list[Path]) -> None:
    base_target: Path = write_layer(paths.BASE_LAYER)

    view_index()

    assert opened == [base_target]


@pytest.mark.parametrize("show3d", [False, True])
def test_opens_only_dataset_layers(tmp_path: Path, opened: list[Path], show3d: bool) -> None:
    name: str = "show3d" if show3d else "msd-index"
    for layer in ("base", "gt", "sensor_metadata", "hand_pose", "captions"):
        target: Path = tmp_path / layer / f"{name}__a.rrd"
        target.parent.mkdir()
        target.touch()
    view.main(Config(rr_config=RerunTyroConfig(headless=True), dataset=Show3dConfig() if show3d else MsdConfig(device="index")))
    assert [path.parent.name for path in opened] == (["base", "hand_pose", "captions"] if show3d else ["base", "gt", "sensor_metadata"])


def write_bases(*parts: tuple[str, ...]) -> list[Path]:
    """Put an empty base rrd of each msd-index sequence in the base layer directory."""
    written: list[Path] = []
    for sequence_parts in parts:
        target: Path = paths.rrd_path(paths.output_root(), layer=paths.BASE_LAYER, identity=SequenceIdentity("msd-index", sequence_parts))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
        written.append(target)
    return written


def view_selection(*sequences: str) -> None:
    view.main(Config(rr_config=RerunTyroConfig(headless=True), dataset=MsdConfig(device="index", sequences=sequences)))


def test_the_selection_opens_the_one_recording_it_names(opened: list[Path]) -> None:
    targets = write_bases(("MIO_others", "MIO09"), ("MIO_others", "MIO10"))
    view_selection("MIO10")
    assert opened == [targets[1]]


@pytest.mark.parametrize(
    ("sequences", "error"),
    [(("MIO_others",), "names 2 recordings"), (("MIO09", "MIO10"), "names 2 recordings"), (("MIO11",), "No sequence matches 'MIO11'")],
    ids=["one-entry-two-matches", "two-entries", "no-match"],
)
def test_the_selection_must_name_exactly_one_recording(opened: list[Path], sequences: tuple[str, ...], error: str) -> None:
    write_bases(("MIO_others", "MIO09"), ("MIO_others", "MIO10"))
    with pytest.raises(ValueError, match=error):
        view_selection(*sequences)
    assert opened == []


def test_the_selection_reads_parts_that_end_in_underscores(opened: list[Path], tmp_path: Path) -> None:
    base: Path = tmp_path / paths.BASE_LAYER
    base.mkdir(parents=True)
    for stem in ("msd-index__day___episode", "msd-index__take____clip"):
        (base / f"{stem}.rrd").touch()
    view_selection("take_/_clip")
    assert opened == [base / "msd-index__take____clip.rrd"]
    with pytest.raises(ValueError, match=r"'episode'.*full recording id"):
        view_selection("episode")  # ("day_", "episode") or ("day", "_episode")
