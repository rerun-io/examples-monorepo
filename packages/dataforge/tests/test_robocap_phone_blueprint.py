"""The phone layout file robocap-live-app ships: written by the build (scripts/build-ios.sh), never committed."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("rerun.chunk", reason="reading the .rbl back needs rerun.chunk")

import rerun.blueprint as rrb  # noqa: E402
from rerun.chunk import RrdReader, StoreEntry  # noqa: E402

from dataforge.apis import robocap_phone_blueprint  # noqa: E402
from dataforge.datasets.robocap import build_phone_blueprint  # noqa: E402
from dataforge.robocap_kalibr import CAMERA_DISPLAY_ORDER  # noqa: E402
from dataforge.writing import blueprint_views  # noqa: E402


def test_the_build_step_writes_the_phone_views_under_the_live_recorders_application_id(tmp_path: Path) -> None:
    """A blueprint applies only to recordings of its application: the live recorder streams as ``robocap``."""
    rbl: Path = tmp_path / "nested" / "robocap-phone.rbl"
    robocap_phone_blueprint.main(robocap_phone_blueprint.Config(output=rbl))

    assert rbl.stat().st_size > 0
    reader: RrdReader = RrdReader(rbl)
    stores: list[StoreEntry] = reader.blueprints()
    assert [store.application_id for store in stores] == ["robocap"] and reader.recordings() == []
    written: list[tuple[str, str]] = []
    for chunk in reader.stream(store=stores[0]).to_chunks():
        batch = chunk.to_record_batch()
        if "ViewBlueprint:class_identifier" in batch.schema.names:
            written.append((batch.column("ViewBlueprint:class_identifier").to_pylist()[0][0], batch.column("ViewBlueprint:display_name").to_pylist()[0][0]))
    expected: list[rrb.View] = blueprint_views(build_phone_blueprint(list(CAMERA_DISPLAY_ORDER)))
    assert sorted(written) == sorted((view.class_identifier, str(view.name)) for view in expected)
