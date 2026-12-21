"""Behavior checks for the GT-clean sub-dataset selection."""

from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import pytest

pytest.importorskip("rerun.catalog", reason="subdataset helpers need the Rerun catalog dependencies")

from arkitscenes_download.subdataset import gt_clean_mask  # noqa: E402


def test_gt_clean_mask_requires_gt_and_bounded_interior_gaps() -> None:
    """Only gt-covered segments within the gap tolerance are selected; missing GT never passes."""
    table = pd.DataFrame(
        {
            "rerun_segment_id": ["clean", "gappy", "boundary", "no_gt"],
            "property:gt_poses:provenance": [["ca1m-v1"], ["ca1m-v1"], ["ca1m-v1"], None],
            "property:gt_poses:max_interior_gap_s": [[0.117], [30.5], [1.0], None],
        }
    )

    mask = gt_clean_mask(table, max_interior_gap_s=1.0)

    assert list(table[mask]["rerun_segment_id"]) == ["clean", "boundary"]


@pytest.mark.integration
def test_copy_blueprints_keeps_names_kinds_and_defaults(tmp_path: Path) -> None:
    """The sub-dataset opens with the source's layouts: same names, the table one a table blueprint, the same defaults."""
    import rerun as rr
    import rerun.blueprint as rrb
    from simplecv.catalog_layers import register_named_blueprint

    from arkitscenes_download.subdataset import copy_blueprints

    files: dict[str, Path] = {name: tmp_path / f"{name.replace(' ', '-')}.rbl" for name in ("dataforge.full.x", "dataforge.full.x portrait")}
    for path in files.values():
        rrb.Blueprint(rrb.Spatial3DView(origin="/world")).save("dataforge.full.x", path)
    with rr.server.Server() as server:
        client = server.client()
        source = client.create_dataset("source")
        register_named_blueprint(source, files["dataforge.full.x"].as_uri(), "dataforge.full.x")
        register_named_blueprint(source, files["dataforge.full.x portrait"].as_uri(), "dataforge.full.x portrait", set_default=False)
        target = client.create_dataset("target")
        assert sorted(copy_blueprints(source, target)) == ["dataforge.full.x", "dataforge.full.x portrait"]
        assert {blueprint.name for blueprint in target.blueprints()} == {"dataforge.full.x", "dataforge.full.x portrait"}
        default = target.default_blueprint()
        assert default is not None and default.name == "dataforge.full.x"


@pytest.mark.integration
def test_the_sub_datasets_blueprints_survive_a_source_republish(tmp_path: Path) -> None:
    """dataforge-register deletes the source's old blueprint files on republish; the target registered its own copies."""
    import rerun as rr
    import rerun.blueprint as rrb
    from simplecv.catalog_layers import register_named_blueprint

    from arkitscenes_download.subdataset import copy_blueprints

    source_file: Path = tmp_path / "dataforge.full.x-20261207.rbl"
    rrb.Blueprint(rrb.Spatial3DView(origin="/world")).save("dataforge.full.x", source_file)
    with rr.server.Server() as server:
        client = server.client()
        source = client.create_dataset("dataforge.full.x")
        register_named_blueprint(source, source_file.as_uri(), "dataforge.full.x")
        target = client.create_dataset("dataforge.full.x-gt-clean")
        copy_blueprints(source, target)
        source_file.unlink()  # what the source's next republish does (register.republish_blueprints)
        blueprint_dataset = target.blueprint_dataset()
        assert blueprint_dataset is not None
        rows = blueprint_dataset.segment_table().select("rerun_storage_urls").to_arrow_table().to_pylist()
        target_files: list[Path] = [Path(urlparse(row["rerun_storage_urls"][0]).path) for row in rows]
        assert target_files and all(path.is_file() and path.parent == tmp_path / "dataforge.full.x-gt-clean" for path in target_files)
