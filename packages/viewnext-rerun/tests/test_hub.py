"""Hugging Face downloads in app.py resolve to the pinned local folders (models/, filled by `pixi run download`)."""

from pathlib import Path

import pytest

from viewnext_rerun.runtime.hub import FOLDERS, LocalHub, pinned_torch_hub_load
from viewnext_rerun.runtime.safety import NO_MODEL


def test_files_resolve_inside_the_repos_local_folder(tmp_path: Path) -> None:
    (tmp_path / "moge-2-vitl-normal").mkdir()
    (tmp_path / "moge-2-vitl-normal" / "model.pt").write_bytes(b"weights")
    hub = LocalHub(tmp_path)
    assert hub.hf_hub_download("Ruicheng/moge-2-vitl-normal", "model.pt") == str(tmp_path / "moge-2-vitl-normal" / "model.pt")


def test_snapshots_resolve_to_the_folder_whatever_the_revision(tmp_path: Path) -> None:
    (tmp_path / "map-anything-apache").mkdir()
    hub = LocalHub(tmp_path)
    folder = hub.snapshot_download("facebook/map-anything-apache", revision="00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a",
                                   allow_patterns=["config.json", "model.safetensors"])
    assert folder == str(tmp_path / "map-anything-apache")


def test_a_missing_file_names_the_download_task(tmp_path: Path) -> None:
    hub = LocalHub(tmp_path)
    with pytest.raises(FileNotFoundError, match="pixi run download"):
        hub.hf_hub_download("Journey9ni/ViewNeXt", "viewnext-6step.safetensors", token=None)


def test_the_hub_knows_no_nsfw_classifier() -> None:
    assert not [repo for repo in FOLDERS if "nsfw" in repo.lower()]


def test_the_no_safety_checker_repo_resolves_without_touching_the_models_folder(tmp_path: Path) -> None:
    assert LocalHub(tmp_path / "does-not-exist").snapshot_download(NO_MODEL, allow_patterns=["*.json"]) == ""


def test_an_unknown_repo_is_refused(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="someone/else"):
        LocalHub(tmp_path).snapshot_download("someone/else")


def _hub_tree(tmp_path: Path) -> Path:
    tree = tmp_path / "dinov2"
    tree.mkdir()
    (tree / "hubconf.py").write_text("def dinov2_vitg14(**kwargs):\n    return ('pinned tree', kwargs)\n")
    return tree


def test_torch_hub_github_repos_load_from_the_pinned_local_tree(tmp_path: Path) -> None:
    import torch.hub

    load = pinned_torch_hub_load({"facebookresearch/dinov2": _hub_tree(tmp_path)}, torch.hub.load)
    assert load("facebookresearch/dinov2", "dinov2_vitg14", force_reload=False, pretrained=False) == ("pinned tree", {"pretrained": False})
    assert load("facebookresearch/dinov2:main", "dinov2_vitg14") == ("pinned tree", {})


def test_torch_hub_refuses_an_unpinned_github_repo(tmp_path: Path) -> None:
    import torch.hub

    load = pinned_torch_hub_load({"facebookresearch/dinov2": _hub_tree(tmp_path)}, torch.hub.load)
    with pytest.raises(RuntimeError, match="someone/else.*not pinned"):
        load("someone/else", "model")


def test_torch_hub_local_loads_pass_through(tmp_path: Path) -> None:
    import torch.hub

    tree = _hub_tree(tmp_path)
    load = pinned_torch_hub_load({}, torch.hub.load)
    assert load(str(tree), "dinov2_vitg14", source="local") == ("pinned tree", {})
