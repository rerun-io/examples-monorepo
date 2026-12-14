"""Serve Hugging Face and torch.hub lookups from local pinned folders."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from viewnext_rerun.runtime.safety import NO_MODEL

FOLDERS: dict[str, str] = {
    "Journey9ni/ViewNeXt": "ViewNeXt",
    "Ruicheng/moge-2-vitl-normal": "moge-2-vitl-normal",
    "facebook/map-anything-apache": "map-anything-apache",
    "google/gemma-4-E4B-it": "gemma-4-E4B-it",
    "MiniMaxAI/MiniMax-H3": "MiniMax-H3",
}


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
            raise FileNotFoundError(f"{path} is missing: run `pixi run download`")
        return str(path)

    def snapshot_download(self, repo_id: str, **_: object) -> str:
        if repo_id == NO_MODEL:
            return ""
        folder: Path = self.folder(repo_id)
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} is missing: run `pixi run download`")
        return str(folder)


def pinned_torch_hub_load(repos: dict[str, Path], original: Callable[..., Any]) -> Callable[..., Any]:
    def load(repo_or_dir: str, model: str, *args: Any, source: str = "github", force_reload: bool = False, **kwargs: Any) -> Any:
        if source == "local":
            return original(repo_or_dir, model, *args, source=source, force_reload=force_reload, **kwargs)
        repo: str = repo_or_dir.split(":", 1)[0]
        if repo not in repos:
            raise RuntimeError(f"torch.hub: {repo_or_dir} is not pinned (pinned: {sorted(repos)}); add a recipe for it")
        return original(str(repos[repo]), model, *args, source="local", **kwargs)

    return load
