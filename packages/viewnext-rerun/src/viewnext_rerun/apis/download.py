"""Tyro CLI wrapper for downloading pinned ViewNeXt weights."""

from dataclasses import dataclass
from pathlib import Path

from viewnext_rerun.download import REPOS, fetch, fetch_geometry, models_dir
from viewnext_rerun.studio import GEOMETRY_MODELS


@dataclass(frozen=True, slots=True)
class Config:
    """Configuration for downloading ViewNeXt model weights."""

    models: Path | None = None
    """Destination directory for pinned weights (defaults to ``$VIEWNEXT_MODELS`` or ``data/models``)."""


def main(config: Config) -> None:
    """Download every pinned model repository if missing or incomplete.

    Args:
        config: Download directory configuration.
    """
    from huggingface_hub import snapshot_download

    target: Path = config.models if config.models is not None else models_dir()
    target.mkdir(parents=True, exist_ok=True)
    for repo in REPOS:
        print(fetch(repo, target, snapshot_download), flush=True)
    for name in GEOMETRY_MODELS:
        print(fetch_geometry(name), flush=True)
    print("DOWNLOAD-DONE")
