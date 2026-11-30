"""The GVHMR compatibility links.

In the monorepo every weight comes from the pixi download task (``_fdanyone-download``, ``fdanyone_rerun.download``);
upstream's on-demand Hugging Face, example-clip and interactive SMPL-X downloads are not copied.
"""

from __future__ import annotations

import os
from pathlib import Path

from fdanyone.assets import DOWNLOAD_COMMAND, GVHMR_LINKS, SMPLX_MODEL
from fdanyone.errors import AssetError


def require_gvhmr_checkout(gvhmr_root: str | Path) -> Path:
    root = Path(gvhmr_root).expanduser().resolve()
    if not (root / "hmr4d/__init__.py").is_file():
        raise AssetError(
            f"GVHMR is not initialized at {root}. Run `git submodule update --init third_party/GVHMR` first."
        )
    return root


def _ensure_link(source: Path, destination: Path) -> None:
    source = source.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        try:
            if destination.resolve(strict=True).samefile(source):
                return
        except FileNotFoundError:
            pass
        destination.unlink()
    elif destination.exists():
        if destination.samefile(source):
            return
        raise AssetError(
            f"GVHMR asset location is occupied by an unrelated file: {destination}. "
            f"Move it away so the downloaded {source.name} can be linked."
        )
    relative = os.path.relpath(source, start=destination.parent)
    destination.symlink_to(relative)


def create_classic_gvhmr_links(
    model_dir: str | Path = "models",
    gvhmr_root: str | Path = "third_party/GVHMR",
    *,
    require_models: bool = True,
    require_smplx: bool = True,
) -> Path:
    """Create the ignored compatibility links expected by upstream GVHMR."""

    root = require_gvhmr_checkout(gvhmr_root)
    models = Path(model_dir).expanduser().resolve()
    for relative, target in GVHMR_LINKS:
        source = models / relative
        if not source.is_file():
            required = require_smplx if relative == SMPLX_MODEL else require_models
            if required:
                raise AssetError(f"Model file is missing: {source}. Run `{DOWNLOAD_COMMAND}` first.")
            continue
        _ensure_link(source, root / target)
    return root
