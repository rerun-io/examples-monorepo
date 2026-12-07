"""The ARKitScenes layer contract: dataforge's ids and exoego:v2 paths."""

from pathlib import Path

from arkitscenes_download.paths import (
    CONFIDENCE,
    DEPTH,
    DEPTH_PROMPTDA,
    ENV_MESH,
    FRAME_SELECTION_WIDE,
    GT_BOXES,
    LASER,
    LASER_DEPTH,
    LASER_RIG,
    NORMALS_SPLAT_WIDE,
    PINHOLE_WIDE,
    PROMPTDA_MESH,
    SPLATS,
    current_layer_file,
    recording_id,
)


def test_dataforge_layout() -> None:
    """ARKit depth is its own camera; the ARKit mesh and boxes and the laser GT sit under /world/gt; predictions under pred."""
    assert DEPTH == "world/rig_00/cam_02/pinhole/depth"
    assert CONFIDENCE == "world/rig_00/cam_02/pinhole/confidence"
    assert ENV_MESH == "world/gt/env_mesh"
    assert GT_BOXES == "world/gt/boxes"
    assert LASER == "world/gt/laser"
    assert LASER_RIG == "world/gt/laser/rig_00"
    assert LASER_DEPTH == "world/gt/laser/rig_00/cam_00/pinhole/depth"
    assert DEPTH_PROMPTDA == "world/rig_00/cam_00/pinhole/pred/promptda/depth"
    assert PROMPTDA_MESH == "world/pred/promptda/mesh"
    assert SPLATS == "world/pred/gauss_surf/splats"
    assert FRAME_SELECTION_WIDE.startswith(f"{PINHOLE_WIDE}/pred/")


def test_wide_splat_normals_share_the_wide_pinhole() -> None:
    assert f"{PINHOLE_WIDE}/normals_splat" == NORMALS_SPLAT_WIDE


def test_recording_id_is_dataforge_identity() -> None:
    assert recording_id("47430408") == "arkitscenes__47430408"


def test_current_layer_file_takes_the_newest_rebuilt_version(tmp_path: Path) -> None:
    """dataforge never rewrites a registered file: a rebuild lands in ``<layer>/v<stamp>/``, and the newest one counts."""
    plain: Path = tmp_path / "base" / "arkitscenes__1.rrd"
    assert current_layer_file(tmp_path, "base", "1") == plain
    for stamp in ("v20261207-010000-000000", "v20261207-020000-000000"):
        (tmp_path / "base" / stamp).mkdir(parents=True)
        (tmp_path / "base" / stamp / plain.name).touch()
    assert current_layer_file(tmp_path, "base", "1") == tmp_path / "base" / "v20261207-020000-000000" / plain.name
