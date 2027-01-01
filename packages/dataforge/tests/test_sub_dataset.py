"""A sub-dataset (``SubDataset``): the parent's layer files registered by URI beside the dataset's own layers, on a real
in-process catalog server with synthetic recordings."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import pytest
import rerun as rr
import rerun.blueprint as rrb

pytest.importorskip("rerun.catalog", reason="catalog dependencies are optional outside the dataforge catalog environment")

from rerun.catalog import DatasetEntry  # noqa: E402

from dataforge import blueprints, paths, schema, writing  # noqa: E402
from dataforge.apis import register  # noqa: E402
from dataforge.datasets.base import DataforgeDataset, SubDataset, SubDatasetConfig  # noqa: E402
from dataforge.identity import SequenceIdentity  # noqa: E402

PARENT_LAYERS: tuple[str, ...] = (paths.BASE_LAYER, paths.HAND_POSE_LAYER)


@dataclass
class ChildConfig(SubDatasetConfig):
    command = "child"
    parent = "mother"
    _target: type = field(default_factory=lambda: ChildDataset)
    root: Path = Path("raw/child")


class ChildDataset(SubDataset[ChildConfig, None]):
    layers = (*PARENT_LAYERS, paths.BODY_POSE_LAYER)
    parent_layers: ClassVar[tuple[str, ...]] = PARENT_LAYERS

    def download(self) -> None:
        raise NotImplementedError

    def discover(self) -> list[tuple[SequenceIdentity, None]]:
        return [(SequenceIdentity("mother", ("a",)), None)]

    def convert(self, identity: SequenceIdentity, source: None, *, force: bool) -> Path:
        targets, pending = self.pending_layers(identity, force=force, roots=[self.config.root])
        writers: dict[str, Callable[[rr.RecordingStream], None]] = {
            paths.BODY_POSE_LAYER: lambda recording: rr.log("/world/gt/people/person_00", rr.AnyValues(source="child"), static=True, recording=recording)
        }
        self.write_layers(identity, targets, pending, writers)
        return targets[paths.BASE_LAYER]

    def default_blueprint(self) -> rrb.Blueprint:
        return rrb.Blueprint(rrb.Spatial3DView(origin="/world"), blueprints.time_panel())

    def table_blueprint(self) -> rrb.Blueprint:
        return blueprints.exoego_table_blueprint(rrb.Spatial3DView(origin="/world"), blueprints.camera_view("cam", 0, 0))


def write_rrd(path: Path, entity: str) -> Path:
    """One recording, its id the file stem, with one timed row."""
    with writing.atomic_recording(path, recording_id=path.stem) as recording:
        recording.set_time(schema.TIMELINE, duration=1.0)
        recording.log(entity, rr.Points3D([[0.0, 0.0, 1.0]]))
    return path


@pytest.fixture
def tier_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The parent's tree (3 segments, the third without ``hand_pose``) and the child's own layer for the last two of them."""
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tmp_path / "child"))
    for name in ("a", "b", "c"):
        write_rrd(tmp_path / f"mother/base/mother__{name}.rrd", "/world/rig_00")
    for name in ("a", "b"):
        write_rrd(tmp_path / f"mother/hand_pose/mother__{name}.rrd", "/world/gt/coco133_xyz")
    for name in ("b", "c"):
        write_rrd(tmp_path / f"child/body_pose/mother__{name}.rrd", "/world/gt/people/person_00")
    return tmp_path


def registered(entry: DatasetEntry) -> dict[str, dict[str, str]]:
    """``{segment: {layer: storage url}}`` of a catalog dataset."""
    rows = entry.segment_table().select("rerun_segment_id", "rerun_layer_names", "rerun_storage_urls").to_arrow_table().to_pylist()
    return {row["rerun_segment_id"]: dict(zip(row["rerun_layer_names"], row["rerun_storage_urls"], strict=True)) for row in rows}


def file_state(root: Path) -> dict[Path, tuple[int, bytes]]:
    return {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def server() -> Iterator[rr.server.Server]:
    with rr.server.Server(port=0) as running:
        yield running


def register_child(server: rr.server.Server, sequences: tuple[str, ...] | None = None) -> None:
    """``dataforge-register`` on the toy dataset, set after init: the config's type is the registry's union."""
    config: register.Config = register.Config(catalog_url=server.url())
    config.dataset = ChildConfig(sequences=sequences)  # pyrefly: ignore[bad-assignment]
    register.main(config)


def test_register_takes_the_parents_files_of_the_labelled_segments_and_leaves_the_parent_alone(tier_root: Path, server: rr.server.Server) -> None:
    mother: DatasetEntry = server.client().create_dataset("dataforge.full.mother")
    for layer in PARENT_LAYERS:
        mother.register([path.as_uri() for path in sorted((tier_root / "mother" / layer).glob("*.rrd"))], layer_name=layer).wait()
    mother_before: dict[str, dict[str, str]] = registered(mother)
    files_before: dict[Path, tuple[int, bytes]] = file_state(tier_root / "mother")

    def uri(folder: str, layer: str, name: str) -> str:
        return (tier_root / folder / layer / f"mother__{name}.rrd").as_uri()

    expected: dict[str, dict[str, str]] = {
        "mother__b": {"base": uri("mother", "base", "b"), "hand_pose": uri("mother", "hand_pose", "b"), "body_pose": uri("child", "body_pose", "b")},
        "mother__c": {"base": uri("mother", "base", "c"), "body_pose": uri("child", "body_pose", "c")},  # the parent has no hand_pose
    }
    for _ in range(2):  # the second run changes nothing
        register_child(server)
        assert registered(server.client().get_dataset("dataforge.full.child")) == expected
    assert registered(mother) == mother_before
    assert mother.blueprints() == []
    assert file_state(tier_root / "mother") == files_before


def test_register_selects_by_key_and_refuses_a_segment_without_our_labels(tier_root: Path, server: rr.server.Server) -> None:
    register_child(server, ("c",))
    assert list(registered(server.client().get_dataset("dataforge.full.child"))) == ["mother__c"]
    with pytest.raises(ValueError, match="'a'"):
        register_child(server, ("a",))


def test_a_layer_of_ours_without_a_parent_base_is_refused(tier_root: Path) -> None:
    write_rrd(tier_root / "child/body_pose/mother__orphan.rrd", "/world/gt/people/person_00")
    with pytest.raises(FileNotFoundError, match="mother__orphan"):
        ChildConfig().setup().layer_files(ChildDataset.layers)


def test_convert_writes_only_our_layer_and_returns_the_parents_base(tier_root: Path) -> None:
    before: dict[Path, tuple[int, bytes]] = file_state(tier_root / "mother")
    dataset: DataforgeDataset = ChildConfig().setup()
    identity: SequenceIdentity = SequenceIdentity("mother", ("a",))
    assert dataset.convert(identity, None, force=False) == tier_root / "mother/base/mother__a.rrd"
    own: Path = tier_root / "child/body_pose/mother__a.rrd"
    assert own.is_file()
    dataset.convert(identity, None, force=True)  # force versions our layer only
    assert len(list(own.parent.glob("v*/mother__a.rrd"))) == 1
    assert file_state(tier_root / "mother") == before
    assert not (tier_root / "child/base").exists()
    _, pending = dataset.pending_layers(identity, force=True, roots=[tier_root / "mother"])  # reading below a protected root is fine
    assert pending == [paths.BODY_POSE_LAYER]


def test_parent_root_overrides_the_sibling_folder(tier_root: Path) -> None:
    (tier_root / "mother").rename(tier_root / "elsewhere")
    files: dict[str, list[Path]] = ChildConfig(parent_root=tier_root / "elsewhere").setup().layer_files(ChildDataset.layers)
    assert [path.parent.parent.name for path in files[paths.BASE_LAYER]] == ["elsewhere", "elsewhere"]


def test_our_output_never_lands_in_the_parents_tree(tier_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAFORGE_OUTPUT_ROOT", str(tier_root / "mother"))
    with pytest.raises(ValueError, match="protected input"):
        _ = ChildConfig().parent_tree
