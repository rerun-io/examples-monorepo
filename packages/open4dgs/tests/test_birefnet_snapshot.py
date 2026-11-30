"""Where the mattes find their BiRefNet snapshot: the revision-named directory, else an older flat install, else an error."""

from pathlib import Path

import pytest

from open4dgs.birefnet_snapshot import BIREFNET_FILES, BIREFNET_REVISION, resolve_snapshot, snapshot_dir


def _fill(directory: Path, short: str | None = None) -> Path:
    """Files of the snapshot's sizes (sparse, so the 444 MB weights cost nothing); ``short`` gets one byte less."""
    directory.mkdir(parents=True)
    for file in BIREFNET_FILES:
        with (directory / file.name).open("wb") as handle:
            handle.truncate(file.size - (1 if file.name == short else 0))
    return directory


def test_the_snapshot_is_named_after_its_revision(tmp_path: Path) -> None:
    assert snapshot_dir(tmp_path) == tmp_path / f"birefnet-{BIREFNET_REVISION[:12]}"


def test_the_revision_named_snapshot_comes_first(tmp_path: Path) -> None:
    _fill(tmp_path / "birefnet")
    keyed: Path = _fill(snapshot_dir(tmp_path))
    assert resolve_snapshot(tmp_path) == keyed


def test_an_older_flat_install_still_resolves(tmp_path: Path) -> None:
    flat: Path = _fill(tmp_path / "birefnet")
    _fill(snapshot_dir(tmp_path), short="model.safetensors")  # an interrupted download does not count
    assert resolve_snapshot(tmp_path) == flat


def test_an_override_wins_and_a_missing_snapshot_says_how_to_get_it(tmp_path: Path) -> None:
    assert resolve_snapshot(tmp_path, tmp_path / "mine") == tmp_path / "mine"
    with pytest.raises(FileNotFoundError, match="_fdanyone-download"):
        resolve_snapshot(tmp_path)
