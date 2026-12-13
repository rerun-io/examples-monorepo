"""A base-only ARKitScenes rebuild reads its depth names and pincam values straight from Apple's zips, keeps them packed,
fetches nothing the base never reads, and its cleanup removes a consumed folder in one call."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

PINCAMS: dict[str, str] = {
    "111_100.250.pincam": "256 192 211.5 211.6 127.9 95.1\n",
    "111_100.183.pincam": "256 192 211.4 211.5 127.8 95.0\n",
    "111_100.317.pincam": "256 192 211.6 211.7 128.0 95.2\n",
}
DEPTHS: tuple[str, ...] = ("111_100.317.png", "111_100.183.png", "111_100.250.png")


def write_folder(capture: Path, folder: str, files: dict[str, str], *, packed: bool) -> None:
    """One asset folder as Apple ships it (a zip wrapping ``<folder>/``) or as ``download`` extracts it."""
    if packed:
        with zipfile.ZipFile(capture / f"{folder}.zip", "w") as archive:
            for name, text in files.items():
                archive.writestr(f"{folder}/{name}", text)
        return
    (capture / folder).mkdir(parents=True)
    for name, text in files.items():
        (capture / folder / name).write_text(text)


@pytest.mark.parametrize("packed", [False, True])
def test_depth_names_and_intrinsics_read_the_same_from_a_zip_and_a_folder(tmp_path: Path, packed: bool) -> None:
    """The clock reads the depth timestamps and the base reads the pincam values; both come out the same either way."""
    from dataforge.datasets.arkitscenes_clock import path_timestamps
    from dataforge.datasets.arkitscenes_rig import intrinsics_from_texts
    from dataforge.datasets.arkitscenes_source import asset_texts, list_asset

    capture: Path = tmp_path / "111"
    capture.mkdir()
    write_folder(capture, "lowres_depth", dict.fromkeys(DEPTHS, ""), packed=packed)
    write_folder(capture, "lowres_wide_intrinsics", PINCAMS, packed=packed)

    depth: list[Path] = list_asset(capture, "lowres_depth", ".png")
    np.testing.assert_array_equal(path_timestamps(depth), [100.183, 100.250, 100.317])
    pincams: list[Path] = list_asset(capture, "lowres_wide_intrinsics", ".pincam")
    intrinsics = intrinsics_from_texts(pincams, asset_texts(capture, "lowres_wide_intrinsics", pincams))
    np.testing.assert_array_equal(intrinsics.timestamps, [100.183, 100.250, 100.317])
    np.testing.assert_allclose(intrinsics.matrices[:, 0, 0], [211.4, 211.5, 211.6])
    np.testing.assert_allclose(intrinsics.matrices[0], [[211.4, 0.0, 127.8], [0.0, 211.5, 95.0], [0.0, 0.0, 1.0]])


def test_an_absent_asset_lists_nothing(tmp_path: Path) -> None:
    """A base-only capture has no confidence maps: neither folder nor zip."""
    from dataforge.datasets.arkitscenes_source import list_asset

    assert list_asset(tmp_path, "confidence", ".png") == []


def test_a_base_only_plan_fetches_what_the_base_reads_and_counts_a_kept_zip_as_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No mesh, annotation or confidence; a zip already landed is not fetched again, since base-only never extracts it."""
    import dataforge.datasets.arkitscenes as arkitscenes

    csv_path: Path = tmp_path / "metadata.csv"
    csv_path.write_text("video_id,visit_id,fold,sky_direction,has_laser_scanner_point_clouds,is_in_upsampling,is_in_threedod\n111,7,Training,Up,0,0,1\n")
    monkeypatch.setattr(arkitscenes, "fetch_metadata", lambda root: csv_path)
    capture: Path = tmp_path / "Training" / "111"
    capture.mkdir(parents=True)
    (capture / "lowres_depth.zip").touch()
    plans = arkitscenes.ArkitscenesConfig(root=tmp_path, sequences=("111",), base_only=True).setup().planned()["111"]
    assert sorted(plan.asset for plan in plans) == ["lowres_wide.traj", "lowres_wide_intrinsics", "mov", "ultrawide_intrinsics"]


def test_a_base_only_capture_with_packed_zips_is_discovered_and_its_raw_is_the_zips(tmp_path: Path) -> None:
    from dataforge import paths
    from dataforge.datasets.arkitscenes import ArkitscenesConfig

    capture: Path = tmp_path / "Training" / "111"
    capture.mkdir(parents=True)
    for name in ("111.mov", "lowres_wide.traj", "lowres_depth.zip", "lowres_wide_intrinsics.zip", "ultrawide_intrinsics.zip"):
        (capture / name).touch()
    (capture / "highres_depth").mkdir()
    dataset = ArkitscenesConfig(root=tmp_path, base_only=True).setup()
    found = dataset.discover()
    assert [identity.recording_id for identity, _ in found] == ["arkitscenes__111"]
    assert dataset.layers == (paths.BASE_LAYER,)
    assert sorted(path.name for path in dataset.raw_files(*found[0])) == sorted(
        ["111.mov", "lowres_wide.traj", "lowres_depth.zip", "lowres_wide_intrinsics.zip", "ultrawide_intrinsics.zip"]
    )


def test_cleanup_removes_a_fully_consumed_folder_at_once_and_keeps_a_shared_one(tmp_path: Path) -> None:
    """A folder whose every file convert read goes as soon as the capture converts (one call, not one per file); a folder
    that also holds a file convert never read keeps that file."""
    from dataforge.apis.convert import RawCleanup
    from dataforge.datasets.arkitscenes import FOLDER_SUFFIXES, ArkitscenesConfig, required_files
    from dataforge.timing import ConvertRecord

    capture: Path = tmp_path / "Training" / "111"
    for name in required_files("111"):
        if "." in name:
            capture.mkdir(parents=True, exist_ok=True)
            (capture / name).touch()
        else:
            (capture / name).mkdir(parents=True)
            for index in range(50):
                (capture / name / f"111_{100 + index}.000{FOLDER_SUFFIXES[name]}").touch()
    (capture / "confidence" / "notes.txt").touch()
    dataset = ArkitscenesConfig(root=tmp_path).setup()
    selected = dataset.discover()
    cleanup = RawCleanup(dataset, selected, keep=False)
    cleanup.converted(ConvertRecord("arkitscenes", selected[0][0].recording_id, "v", "t", {}, 0.0, None, {}, "host", skipped=False))
    assert not (capture / "lowres_depth").exists()
    assert sorted(path.name for path in (capture / "confidence").iterdir()) == ["notes.txt"]
    assert not (capture / "111.mov").exists()


def test_an_extracted_zip_lands_whole_under_its_folder_name_and_leaves_no_staging(tmp_path: Path) -> None:
    """Extraction (in its own process) unwraps Apple's ``<folder>/`` and renames the finished tree into place."""
    from dataforge.datasets.arkitscenes_cdn import extract_zip

    write_folder(tmp_path, "lowres_wide_intrinsics", PINCAMS, packed=True)
    extract_zip(tmp_path / "lowres_wide_intrinsics.zip", tmp_path, "lowres_wide_intrinsics")
    assert sorted(path.name for path in (tmp_path / "lowres_wide_intrinsics").iterdir()) == sorted(PINCAMS)
    assert (tmp_path / "lowres_wide_intrinsics" / "111_100.183.pincam").read_text() == PINCAMS["111_100.183.pincam"]
    assert not (tmp_path / ".lowres_wide_intrinsics.extracting").exists()
