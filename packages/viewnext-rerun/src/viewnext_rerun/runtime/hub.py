"""Serve the Space's Hugging Face lookups from local pinned folders."""

from pathlib import Path

from viewnext_rerun.download import REPOS
from viewnext_rerun.runtime.safety import NO_MODEL

UNUSED_REPOS: frozenset[str] = frozenset({NO_MODEL, "facebook/map-anything-apache"})
"""What the Space's `app.py` asks for although it gets a stand-in: the safety checker, and its own multi-view model."""
FOLDERS: dict[str, str] = {repo.repo_id: repo.folder for repo in REPOS}


class LocalHub:
    def __init__(self, models: Path) -> None:
        self.models: Path = models

    def folder(self, repo_id: str) -> Path:
        if repo_id not in FOLDERS:
            raise KeyError(f"{repo_id}: not a model this app downloads (known: {sorted(FOLDERS)})")
        return self.models / FOLDERS[repo_id]

    def hf_hub_download(self, repo_id: str, filename: str, **_: object) -> str:
        path: Path = self.folder(repo_id) / filename
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing: run `pixi run -e viewnext-rerun _viewnext-download`")
        return str(path)

    def snapshot_download(self, repo_id: str, **_: object) -> str:
        if repo_id in UNUSED_REPOS:
            return ""
        folder: Path = self.folder(repo_id)
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} is missing: run `pixi run -e viewnext-rerun _viewnext-download`")
        return str(folder)
