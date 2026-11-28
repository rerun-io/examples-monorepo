"""One layer per stage: each stream writes its own file with its run record, and (with a catalog) registers it on close."""

from dataclasses import dataclass
from pathlib import Path

import pytest
import rerun as rr
import rerun.blueprint as rrb
from rerun.chunk import RrdReader

SEGMENT: str = "clip__v06-seed1-abcdef"


@dataclass
class _Config:
    """What the run record records as the run's config."""

    name: str = "test"


def _layers(tmp_path: Path, catalog_url: str | None = None):  # noqa: ANN202 (RunLayers: imported after beartype's hook)
    from simplecv.run_record import start_run

    from fdanyone_rerun.layers import LayerTarget, RunLayers

    target = LayerTarget(output_dir=tmp_path / "layers", dataset="fdanyone-layers-test", catalog_url=catalog_url)
    return RunLayers(SEGMENT, target, lambda _stream: [], start_run(_Config(), source=Path(__file__)))


def _entities(path: Path) -> set[str]:
    return {str(chunk.entity_path) for chunk in RrdReader(path).stream().to_chunks()}


def test_each_layer_is_its_own_file_with_its_run_record(tmp_path: Path) -> None:
    layers = _layers(tmp_path)
    base: rr.RecordingStream = layers.open("base")
    views: rr.RecordingStream = layers.open("views")
    base.log("/world/source/pinhole/video", rr.TextDocument("the clip"))
    views.log("/world/rig_00/cam_00/pinhole", rr.TextDocument("a view"))
    with pytest.raises(ValueError, match="already open"):
        layers.open("base")
    layers.close("base")
    layers.close("views")
    with pytest.raises(ValueError, match="written"):
        layers.open("views")  # a layer file is written once

    assert [store.recording_id for store in RrdReader(layers.path("base")).recordings()] == [SEGMENT]
    assert {"/world/source/pinhole/video", "/__properties/run_base", "/__properties"} <= _entities(layers.path("base"))
    views_entities: set[str] = _entities(layers.path("views"))
    assert {"/world/rig_00/cam_00/pinhole", "/__properties/run_views"} <= views_entities
    assert "/__properties" not in views_entities, "only the base layer carries the recording's own properties"
    assert not any(path.suffix == ".rbl" for path in layers.directory.iterdir()), "no layer file carries a blueprint"


def test_a_segment_is_written_once_and_an_abort_leaves_open_layers_unregistered(tmp_path: Path) -> None:
    from fdanyone_rerun.layers import merge_layers

    layers = _layers(tmp_path)
    layers.open("base").log("/a", rr.TextDocument("a"))
    layers.close("base")
    layers.open("train").log("/b", rr.TextDocument("b"))
    layers.abort()
    with pytest.raises(FileExistsError):
        _layers(tmp_path)  # the same segment again: its files are never written twice
    merged: Path = merge_layers(layers, tmp_path / "merged.rrd", rrb.Blueprint(rrb.TextDocumentView(origin="/a")))
    assert {"/a", "/b"} <= _entities(merged)
    assert RrdReader(merged).blueprints(), "the download carries the run's final layout"


@pytest.mark.integration  # a catalog server (in process)
def test_closed_layers_and_named_layouts_land_on_the_catalog(tmp_path: Path) -> None:
    from fdanyone_rerun.layers import register_blueprints

    with rr.server.Server() as server:
        layers = _layers(tmp_path, server.url())
        for layer in ("base", "views"):
            layers.open(layer).log(f"/{layer}", rr.TextDocument(layer))
            layers.close(layer)
        register_blueprints(layers, [("1 First", rrb.Blueprint(rrb.TextDocumentView(origin="/base"))), ("2 Last", rrb.Blueprint(rrb.TextDocumentView(origin="/views")))], "2 Last")
        entry = layers.entry()
        segments: list[str] = entry.segment_table().to_arrow_table().column("rerun_segment_id").to_pylist()
        default = entry.default_blueprint()
        names: dict[str, bool] = {str(blueprint.name): default is not None and blueprint.id == default.id for blueprint in entry.blueprints()}
        url: str = layers.segment_url()
    assert segments == [SEGMENT]
    assert names == {"1 First": False, "2 Last": True}
    assert url.endswith(f"?segment_id={SEGMENT}")
