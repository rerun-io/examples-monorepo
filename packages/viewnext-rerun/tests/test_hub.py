"""Hugging Face downloads in app.py resolve to the pinned local folders (models/, filled by `pixi run -e viewnext-rerun _viewnext-download`)."""

from pathlib import Path

import pytest

from viewnext_rerun.runtime.hub import FOLDERS, LocalHub
from viewnext_rerun.runtime.safety import NO_MODEL


def test_files_resolve_inside_the_repos_local_folder(tmp_path: Path) -> None:
    (tmp_path / "moge-2-vitl-normal").mkdir()
    (tmp_path / "moge-2-vitl-normal" / "model.pt").write_bytes(b"weights")
    hub = LocalHub(tmp_path)
    assert hub.hf_hub_download("Ruicheng/moge-2-vitl-normal", "model.pt") == str(tmp_path / "moge-2-vitl-normal" / "model.pt")


def test_snapshots_resolve_to_the_folder_whatever_the_revision(tmp_path: Path) -> None:
    (tmp_path / "gemma-4-E4B-it").mkdir()
    assert LocalHub(tmp_path).snapshot_download("google/gemma-4-E4B-it", revision="4ecc2ba", allow_patterns=["*.json"]) == str(tmp_path / "gemma-4-E4B-it")


def test_the_spaces_own_multi_view_model_is_not_looked_up(tmp_path: Path) -> None:
    """monopriors loads the multi-view models; the Space's `app.py` gets a stand-in for its own."""
    assert LocalHub(tmp_path / "does-not-exist").snapshot_download("facebook/map-anything-apache", revision="00f9c24") == ""


def test_a_missing_file_names_the_download_task(tmp_path: Path) -> None:
    hub = LocalHub(tmp_path)
    with pytest.raises(FileNotFoundError, match="_viewnext-download"):
        hub.hf_hub_download("Journey9ni/ViewNeXt", "viewnext-6step.safetensors", token=None)


def test_the_hub_knows_no_nsfw_classifier() -> None:
    assert not [repo for repo in FOLDERS if "nsfw" in repo.lower()]


def test_the_no_safety_checker_repo_resolves_without_touching_the_models_folder(tmp_path: Path) -> None:
    assert LocalHub(tmp_path / "does-not-exist").snapshot_download(NO_MODEL, allow_patterns=["*.json"]) == ""


def test_an_unknown_repo_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="someone/else"):
        LocalHub(tmp_path).snapshot_download("someone/else")
