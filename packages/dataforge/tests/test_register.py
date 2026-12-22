"""``dataforge-register`` layer fan-out, against a fake catalog client (no server)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pyarrow as pa
import pytest

pytest.importorskip("rerun.catalog", reason="catalog dependencies are optional outside the dataforge catalog environment")

from rerun.catalog import DatasetEntry, OnDuplicateSegmentLayer  # noqa: E402

from dataforge import paths  # noqa: E402
from dataforge.apis import register  # noqa: E402
from dataforge.apis.register import Config  # noqa: E402
from dataforge.datasets.msd import MsdConfig  # noqa: E402
from dataforge.datasets.robocap import RobocapConfig  # noqa: E402
from dataforge.datasets.show3d import Show3dConfig  # noqa: E402


@dataclass
class FakeRegistration:
    """Stand-in for the task ``DatasetEntry.register`` returns."""

    def wait(self) -> None:
        """The real call returns a task the caller must drive to completion."""


@dataclass
class FakeEntry:
    """Records every registration so a test can assert the per-layer fan-out."""

    registered: dict[str, list[str]] = field(default_factory=dict)
    duplicates: dict[str, Any] = field(default_factory=dict)
    """The ``on_duplicate`` policy each layer was registered under."""
    registrations: list[tuple[str, bool, bool]] = field(default_factory=list)
    """``(uri, set_default, segment_table)`` of every ``register_blueprint`` / ``register_table_blueprint`` call."""
    names: dict[str, str] = field(default_factory=dict)
    """Blueprint name by entry id; names are unique within the dataset."""
    opened_as: tuple[str, str] = ("", "")
    """``(catalog url, dataset name)`` the client was asked for."""
    blueprint_rows: dict[str, str] = field(default_factory=dict)
    """Registered blueprint entries (id -> storage url), as the hidden blueprint dataset lists them."""
    unregistered: list[str] = field(default_factory=list)
    """Blueprint entry ids dropped from the blueprint dataset."""

    def register(self, uris: list[str], *, layer_name: str, on_duplicate: Any) -> FakeRegistration:
        self.registered[layer_name] = list(uris)
        self.duplicates[layer_name] = on_duplicate
        return FakeRegistration()

    def register_blueprint(self, uri: str, name: str, *, set_default: bool = True) -> SimpleNamespace:
        return self._add(uri, name, set_default, segment_table=False)

    def register_table_blueprint(self, uri: str, name: str, *, set_default: bool = True) -> SimpleNamespace:
        return self._add(uri, name, set_default, segment_table=True)

    def _add(self, uri: str, name: str, set_default: bool, *, segment_table: bool) -> SimpleNamespace:
        assert name not in self.names.values(), f"blueprint name {name!r} is taken"  # AlreadyExistsError on a real catalog
        self.registrations.append((uri, set_default, segment_table))
        entry_id: str = f"rec_new_{len(self.registrations)}"
        self.blueprint_rows[entry_id] = uri  # the server lists new entries beside the old ones
        self.names[entry_id] = name
        return SimpleNamespace(id=entry_id, name=name)

    def blueprints(self) -> list[SimpleNamespace]:
        """The named entries, each renameable like a ``RegisteredBlueprint``."""

        def renamer(entry_id: str):  # noqa: ANN202 — stands in for RegisteredBlueprint.rename
            def rename(new_name: str) -> None:
                assert new_name not in self.names.values()
                self.names[entry_id] = new_name

            return rename

        return [SimpleNamespace(id=entry_id, name=name, rename=renamer(entry_id)) for entry_id, name in self.names.items()]

    def blueprint_dataset(self) -> FakeEntry:
        """The real entry has a hidden per-dataset blueprint dataset; one object plays both here."""
        return self

    def unregister(self, *, segments_to_drop: list[str], layers_to_drop: list[str]) -> FakeRegistration:
        assert layers_to_drop == [], "a refresh drops whole blueprint entries, never single layers"
        self.unregistered.extend(segments_to_drop)
        for entry_id in segments_to_drop:
            self.names.pop(entry_id, None)  # an unregistered blueprint frees its name
        return FakeRegistration()

    def segment_table(self) -> SimpleNamespace:
        """Just enough of the segment-table DataFrame: its column names, and the rows a blueprint dataset lists."""
        rows: pa.Table = pa.table(
            {
                "rerun_segment_id": list(self.blueprint_rows),
                "rerun_storage_urls": [[uri] for uri in self.blueprint_rows.values()],
                "rerun_layer_names": [list(self.registered)] * len(self.blueprint_rows),
            }
        )
        return SimpleNamespace(
            schema=lambda: SimpleNamespace(names=["rerun_segment_id", "property:RecordingInfo:name"]),
            select=lambda *columns: SimpleNamespace(to_arrow_table=lambda: rows.select(list(columns))),
        )


@dataclass
class FakeClient:
    """``CatalogClient`` replacement that hands out one shared entry."""

    url: str
    shared: ClassVar[FakeEntry] = FakeEntry()
    """The entry every instance returns; the fixture replaces it per test."""

    def create_dataset(self, name: str, *, exist_ok: bool = False) -> DatasetEntry:
        FakeClient.shared.opened_as = (self.url, name)
        entry = MagicMock(spec=DatasetEntry, wraps=FakeClient.shared)
        entry.blueprint_dataset.return_value = entry
        return entry


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch) -> FakeEntry:
    """Point the output root at a tmp tree and swap the catalog types for fakes.

    The client wraps the fake entry in a DatasetEntry-spec mock: beartype checks
    ``republish_blueprints(entry: DatasetEntry, ...)`` under ``PIXI_DEV_MODE``
    against the real class, which a module-level patch cannot replace.
    """
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path))
    entry: FakeEntry = FakeEntry()
    monkeypatch.setattr(FakeClient, "shared", entry)
    monkeypatch.setattr(register, "CatalogClient", FakeClient)
    return entry


def make_rrds(root: Path, layer: str, names: list[str]) -> list[Path]:
    """Create empty rrds for one layer, plus a decoy another dataset owns."""
    layer_root: Path = root / layer
    layer_root.mkdir(parents=True, exist_ok=True)
    (layer_root / "selfcap__other.rrd").write_bytes(b"")
    written: list[Path] = []
    for name in names:
        target: Path = layer_root / name
        target.write_bytes(b"")
        written.append(target)
    return written


def test_registers_base_and_gt_as_separate_layers(tmp_path: Path, catalog: FakeEntry) -> None:
    base: list[Path] = make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd", "robocap__b.rrd"])
    gt: list[Path] = make_rrds(tmp_path, paths.GT_LAYER, ["robocap__a.rrd"])
    register.main(Config(dataset=RobocapConfig()))
    assert catalog.registered[paths.BASE_LAYER] == [path.resolve().as_uri() for path in base]
    assert catalog.registered[paths.GT_LAYER] == [path.resolve().as_uri() for path in gt]
    # The decoy rrds are another dataset's.
    assert catalog.opened_as == ("rerun+http://127.0.0.1:51235", "dataforge.full.robocap")


def test_gt_is_optional(tmp_path: Path, catalog: FakeEntry) -> None:
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])
    register.main(Config(dataset=RobocapConfig()))
    assert paths.GT_LAYER not in catalog.registered


def test_base_is_required(tmp_path: Path, catalog: FakeEntry) -> None:
    make_rrds(tmp_path, paths.GT_LAYER, ["robocap__a.rrd"])
    with pytest.raises(FileNotFoundError, match=paths.BASE_LAYER):
        register.main(Config(dataset=RobocapConfig()))


def registered_files(catalog: FakeEntry) -> list[Path]:
    """The files behind every ``register_blueprint`` call, in call order."""
    return [Path(uri.removeprefix("file://")) for uri, _, _ in catalog.registrations]


def test_every_run_registers_both_blueprints_as_the_defaults(tmp_path: Path, catalog: FakeEntry) -> None:
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])
    register.main(Config(dataset=RobocapConfig()))
    assert [(set_default, segment_table) for _, set_default, segment_table in catalog.registrations] == [(True, False), (True, True)]
    assert all(path.exists() for path in registered_files(catalog))


def test_a_run_retires_the_blueprint_entries_it_replaces(tmp_path: Path, catalog: FakeEntry, monkeypatch) -> None:
    """Every entry listed before the run is unregistered; only the old files in this dataset's blueprint
    directory are deleted, also under the default relative output root."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", "rrd")  # relative, like the default; registered URLs are absolute
    root: Path = tmp_path / "rrd"
    make_rrds(root, paths.BASE_LAYER, ["robocap__a.rrd"])
    blueprint_dir: Path = (root / "blueprints").resolve()
    blueprint_dir.mkdir()
    old: list[Path] = [blueprint_dir / "dataforge.full.robocap.rbl", blueprint_dir / "dataforge.full.robocap-table.rbl"]
    foreign: Path = tmp_path / "elsewhere.rbl"
    for path in (*old, foreign):
        path.write_bytes(b"rbl")
    catalog.blueprint_rows = {"rec_default": old[0].as_uri(), "rec_table": old[1].as_uri(), "rec_foreign": foreign.as_uri()}
    register.main(Config(dataset=RobocapConfig()))
    assert all(path.exists() and path.parent == blueprint_dir and path not in old for path in registered_files(catalog))
    assert sorted(catalog.unregistered) == ["rec_default", "rec_foreign", "rec_table"], "the two new entries stay"
    assert not any(path.exists() for path in old) and foreign.exists()


def test_retiring_deletes_only_this_datasets_rbl_files(tmp_path: Path, catalog: FakeEntry) -> None:
    """A listed entry goes off the catalog, but its file stays unless it is this dataset's own ``.rbl``: never a layer."""
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])
    blueprint_dir: Path = (tmp_path / "blueprints").resolve()
    blueprint_dir.mkdir()
    mine: Path = blueprint_dir / "dataforge.full.robocap-20260101-000000-000000.rbl"
    other_dataset: Path = blueprint_dir / "other-20260101-000000-000000.rbl"
    layer_file: Path = blueprint_dir / "robocap__a.rrd"
    for path in (mine, other_dataset, layer_file):
        path.write_bytes(b"x")
    catalog.blueprint_rows = {"rec_mine": mine.as_uri(), "rec_other": other_dataset.as_uri(), "rec_layer": layer_file.as_uri()}
    register.main(Config(dataset=RobocapConfig()))
    assert sorted(catalog.unregistered) == ["rec_layer", "rec_mine", "rec_other"]
    assert not mine.exists()
    assert other_dataset.exists() and layer_file.exists()


def test_back_to_back_runs_keep_only_the_latest_blueprints(tmp_path: Path, catalog: FakeEntry) -> None:
    """Two runs inside one second must not share file names, or the second deletes the files it just registered."""
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])
    register.main(Config(dataset=RobocapConfig()))
    register.main(Config(dataset=RobocapConfig()))
    # register_named_blueprint retires each name's holder; the sweep of every listed entry drops them again (a no-op).
    assert sorted(set(catalog.unregistered)) == ["rec_new_1", "rec_new_2"]
    assert sorted((tmp_path / "blueprints").iterdir()) == sorted(registered_files(catalog)[2:])
    assert catalog.names == {"rec_new_3": "default", "rec_new_4": "table"}, "the latest pair holds the stable names"


def test_reports_a_count_per_layer(tmp_path: Path, catalog: FakeEntry, capsys) -> None:
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd", "robocap__b.rrd"])
    make_rrds(tmp_path, paths.GT_LAYER, ["robocap__a.rrd"])
    register.main(Config(dataset=RobocapConfig()))
    printed: str = capsys.readouterr().out
    assert f"2 {paths.BASE_LAYER}" in printed
    assert f"1 {paths.GT_LAYER}" in printed


def test_a_per_device_dataset_registers_only_its_own_two_layers(tmp_path: Path, catalog: FakeEntry, capsys) -> None:
    """msd derives ``msd-<device>``, so one device's layers must not pick up another's."""
    make_rrds(tmp_path, paths.BASE_LAYER, ["msd-g2__MGO_others__MGO09.rrd", "msd-index__MIO_others__MIO09.rrd"])
    make_rrds(tmp_path, paths.GT_LAYER, ["msd-g2__MGO_others__MGO09.rrd", "msd-index__MIO_others__MIO09.rrd"])

    register.main(Config(dataset=MsdConfig(device="g2")))

    assert catalog.opened_as[1] == "dataforge.full.msd-g2"
    for layer in (paths.BASE_LAYER, paths.GT_LAYER):
        assert [Path(uri).name for uri in catalog.registered[layer]] == ["msd-g2__MGO_others__MGO09.rrd"]
    printed: str = capsys.readouterr().out
    assert f"1 {paths.BASE_LAYER}" in printed
    assert f"1 {paths.GT_LAYER}" in printed


def test_registration_skips_duplicates_by_default(tmp_path: Path, catalog: FakeEntry, capsys) -> None:
    """Re-registering a corpus has to stay cheap and idempotent, so SKIP is the default."""
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])

    register.main(Config(dataset=RobocapConfig()))

    assert catalog.duplicates[paths.BASE_LAYER] == OnDuplicateSegmentLayer.SKIP
    assert "skipping duplicates" in capsys.readouterr().out


def test_replace_re_registers_a_regenerated_layer(tmp_path: Path, catalog: FakeEntry, capsys) -> None:
    """A rebuilt layer is a new file at a path the catalog already holds.

    SKIP then leaves the server serving the old registration and says nothing,
    so the rebuilt rrd is simply never seen — which is the failure ``--replace``
    exists for (``rm gt/*.rrd``, a convert, a ``register --replace``).
    """
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])
    make_rrds(tmp_path, paths.GT_LAYER, ["robocap__a.rrd"])

    register.main(Config(dataset=RobocapConfig(), replace=True))

    assert catalog.duplicates[paths.BASE_LAYER] == OnDuplicateSegmentLayer.REPLACE
    assert catalog.duplicates[paths.GT_LAYER] == OnDuplicateSegmentLayer.REPLACE
    assert "replacing duplicates" in capsys.readouterr().out


@pytest.mark.parametrize("show3d", [False, True])
def test_registers_only_dataset_layers(tmp_path: Path, catalog: FakeEntry, show3d: bool) -> None:
    name: str = "show3d" if show3d else "robocap"
    for layer in ("base", "gt", "sensor_metadata", "hand_pose", "captions"):
        make_rrds(tmp_path, layer, [f"{name}__a.rrd"])
    register.main(Config(dataset=Show3dConfig() if show3d else RobocapConfig()))
    assert list(catalog.registered) == (["base", "hand_pose", "captions"] if show3d else ["base", "gt", "sensor_metadata"])


def test_sample_name_subset_and_timing(tmp_path: Path, catalog: FakeEntry) -> None:
    from dataforge.timing import RegisterRecord, load_records

    make_rrds(tmp_path, "base", ["robocap__a.rrd", "robocap__b.rrd"])
    register.main(Config(dataset=RobocapConfig(sequences=("robocap__b",)), catalog_name="robocap-sample"))
    assert catalog.opened_as[1] == "robocap-sample"
    assert [Path(uri).stem for uri in catalog.registered["base"]] == ["robocap__b"]
    record = load_records(tmp_path / "timing/register.jsonl", RegisterRecord)[0]
    assert record.dataset == "robocap-sample"
    assert record.segment_count == 1
    assert set(record.layer_s) == {"base"}
    assert record.total_s >= record.blueprint_s >= 0.0


def test_register_selects_files_by_key_recording_id_or_part(tmp_path: Path, catalog: FakeEntry) -> None:
    names: list[str] = ["msd-g2__MGO_others__MGO09.rrd", "msd-g2__MGO_others__MGO10.rrd", "msd-g2__MGO_short__MGO11.rrd", "msd-g2__MGO_short__MGO12.rrd"]
    make_rrds(tmp_path, paths.BASE_LAYER, names)
    make_rrds(tmp_path, paths.GT_LAYER, names)
    register.main(Config(dataset=MsdConfig(device="g2", sequences=("MGO10", "msd-g2__MGO_short__MGO12", "MGO_short/MGO12"))))
    for layer in (paths.BASE_LAYER, paths.GT_LAYER):
        assert [Path(uri).stem for uri in catalog.registered[layer]] == ["msd-g2__MGO_others__MGO10", "msd-g2__MGO_short__MGO12"]


def test_register_names_every_entry_that_matches_no_file(tmp_path: Path, catalog: FakeEntry) -> None:
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd", "robocap__b.rrd"])
    with pytest.raises(ValueError, match=r"'c', 'robocap__d'.*among 2"):
        register.main(Config(dataset=RobocapConfig(sequences=("a", "c", "robocap__d"))))
    assert not catalog.registered


# ("day_", "episode") and ("take_", "_clip") are legal parts whose underscores touch the "__" joints: splitting the stem
# on "__" reads them back differently.
BOUNDARY_FILES: list[str] = ["robocap__day___episode.rrd", "robocap__take____clip.rrd", "robocap__plain__other.rrd"]


@pytest.mark.parametrize(
    ("sequences", "registered"),
    [
        (("robocap__take____clip",), ["robocap__take____clip"]),
        (("day_/episode", "take_/_clip"), ["robocap__day___episode", "robocap__take____clip"]),
        (("other",), ["robocap__plain__other"]),
    ],
    ids=["recording-id", "full-keys", "unambiguous-part"],
)
def test_register_selects_files_whose_parts_end_in_underscores(
    tmp_path: Path, catalog: FakeEntry, sequences: tuple[str, ...], registered: list[str]
) -> None:
    make_rrds(tmp_path, paths.BASE_LAYER, BOUNDARY_FILES)
    register.main(Config(dataset=RobocapConfig(sequences=sequences)))
    assert [Path(uri).stem for uri in catalog.registered[paths.BASE_LAYER]] == registered


def test_register_asks_for_the_full_id_when_a_part_may_belong_to_either_side_of_a_joint(tmp_path: Path, catalog: FakeEntry) -> None:
    make_rrds(tmp_path, paths.BASE_LAYER, BOUNDARY_FILES)
    with pytest.raises(ValueError, match=r"'episode'.*robocap__day___episode.*full recording id"):
        register.main(Config(dataset=RobocapConfig(sequences=("episode",))))
    assert not catalog.registered


def test_a_datasets_extra_layouts_publish_beside_the_defaults_and_survive_the_next_run(tmp_path: Path, catalog: FakeEntry, monkeypatch) -> None:
    """``extra_blueprints`` adds layouts named by their suffix that never take the default, and the retiring sweep keeps
    the latest of each: the run that publishes them is the one that retires their predecessors."""
    from dataforge.datasets.robocap import RobocapDataset

    monkeypatch.setattr(RobocapDataset, "extra_blueprints", lambda self: [("with gt", self.default_blueprint())])
    make_rrds(tmp_path, paths.BASE_LAYER, ["robocap__a.rrd"])
    register.main(Config(dataset=RobocapConfig()))
    register.main(Config(dataset=RobocapConfig()))
    assert [(set_default, segment_table) for _, set_default, segment_table in catalog.registrations[3:]] == [(True, False), (True, True), (False, False)]
    assert catalog.names == {"rec_new_4": "default", "rec_new_5": "table", "rec_new_6": "with gt"}
    assert sorted((tmp_path / "blueprints").iterdir()) == sorted(registered_files(catalog)[3:]), "the first run's files are gone"
