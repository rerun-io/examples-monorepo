"""Where the weights live and the GVHMR run root that upstream 4DAnyone expects.

The weights come from the ``_fdanyone-download`` pixi task (``fdanyone_rerun.download``, from the manifest in
``fdanyone.assets``) into :func:`model_dir`: a directory named after the manifest's revisions inside
``$FDANYONE_MODEL_DIR`` (the package's ``data/models`` by default). Upstream runs GVHMR as a working tree: it imports ``hmr4d`` from the root and reads
``inputs/checkpoints/...`` relative to it. ``recipes/gvhmr-src`` installs that tree read-only under
``$PREFIX/share/gvhmr-src``, so :func:`gvhmr_root` copies it (10 MB) into a writable root next to the weights; upstream's
``create_classic_gvhmr_links`` then links the checkpoints into its ``inputs/``. A copy, not links: GVHMR finds ``inputs/`` from
``Path(hmr4d.__file__).resolve()``, which would follow a link back into the read-only tree.
"""

import hashlib
import os
import shutil
import sys
from pathlib import Path

from fdanyone.assets import EXAMPLE_CLIPS, HF_REVISION, MODEL_FILES

PACKAGE_ROOT: Path = Path(__file__).resolve().parents[2]
"""``packages/fdanyone-rerun``."""
EXAMPLE_VIDEO: Path = PACKAGE_ROOT / EXAMPLE_CLIPS[0].path
"""The README and Space example clip (``_fdanyone-download``)."""
GVHMR_TREE_ENTRIES: tuple[str, ...] = ("hmr4d", "tools", "LICENSE", "REVISION")
"""What the gvhmr-src tree holds, in copy order: REVISION last, so it marks a complete copy."""


_PINS: str = "".join(f"{file.path} {file.sha256}\n" for file in MODEL_FILES)
MODELS_KEY: str = f"{HF_REVISION[:7]}-{hashlib.sha256(_PINS.encode()).hexdigest()[:8]}"
"""The name of this manifest's weights directory: upstream's revision and a digest of every pinned file. A checkout on
other pins gets another directory, so two checkouts sharing ``$FDANYONE_MODEL_DIR`` never mix their weights."""


def model_store() -> Path:
    """The weights store: ``$FDANYONE_MODEL_DIR``, else the package's ``data/models``. It holds :func:`model_dir` and
    BiRefNet's snapshot (``open4dgs.birefnet_snapshot.snapshot_dir``)."""
    configured: str | None = os.environ.get("FDANYONE_MODEL_DIR")
    return Path(configured).expanduser().resolve() if configured else PACKAGE_ROOT / "data" / "models"


def model_dir() -> Path:
    """The weights directory of this manifest: ``<model_store()>/<MODELS_KEY>``."""
    return model_store() / MODELS_KEY


def gvhmr_root(models: Path, tree: Path | None = None) -> Path:
    """Build (or refresh) ``<models>/gvhmr-root``: a copy of the installed GVHMR tree.

    The copy is refreshed when its ``REVISION`` differs from the installed tree's; ``inputs/`` (upstream's checkpoint
    links) is kept.

    Args:
        models: The weights directory; the root lives inside it so its checkpoint links stay beside the weights.
        tree: The installed GVHMR tree; defaults to this environment's ``share/gvhmr-src``.

    Returns:
        The root to pass to upstream as ``gvhmr_root``.

    Raises:
        FileNotFoundError: When the GVHMR tree is not installed (the environment lacks ``gvhmr-src``).
    """
    source: Path = tree if tree is not None else Path(sys.prefix) / "share" / "gvhmr-src"
    if not (source / "hmr4d" / "__init__.py").is_file():
        raise FileNotFoundError(f"GVHMR is not installed at {source}; use an environment with recipes/gvhmr-src")
    root: Path = models / "gvhmr-root"
    revision: Path = root / "REVISION"
    if revision.is_file() and revision.read_text() == (source / "REVISION").read_text():
        return root
    root.mkdir(parents=True, exist_ok=True)
    for name in GVHMR_TREE_ENTRIES:
        target: Path = root / name
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)
        if (source / name).is_dir():
            shutil.copytree(source / name, target)
        else:
            shutil.copy2(source / name, target)
    return root
