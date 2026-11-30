"""The BiRefNet snapshot the mattes load: its pin, where it lives in a weights store, and how a caller finds it.

One pinned snapshot (ZhengPeng7/BiRefNet at upstream 4DAnyone's revision) serves open4dgs-masks, selfcap and
4DAnyone's 4D person. fdanyone-rerun's downloader fetches :data:`BIREFNET_FILES` into :func:`snapshot_dir` of its store
and checks each file's SHA-256; this module only locates the snapshot.
"""

import os
from dataclasses import dataclass
from pathlib import Path

BIREFNET_REPO_ID: str = "ZhengPeng7/BiRefNet"
BIREFNET_REVISION: str = "e2bf8e4460fc8fa32bba5ea4d94b3233d367b0e4"
DEFAULT_STORE: Path = Path("/mnt/nas/ssd-8tb/fdanyone-rerun/models")
"""The shared weights store on our hosts (``$FDANYONE_MODEL_DIR`` overrides it)."""


@dataclass(frozen=True, slots=True)
class SnapshotFile:
    """One file of the snapshot."""

    name: str
    """Its path in the repo and in the snapshot directory."""
    size: int
    """Bytes."""
    sha256: str
    """Hex digest of the contents."""


BIREFNET_FILES: tuple[SnapshotFile, ...] = (
    SnapshotFile("BiRefNet_config.py", 298, "e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52"),
    SnapshotFile("birefnet.py", 91_896, "208771ae626f653d64128fbf2d6ac9f8e645c5cc5e286258a73ec3322bbfe5ef"),
    SnapshotFile("config.json", 405, "c97ea21569daf66b205491a4635147dd3bc42c7c168b89d7d75b53f67ef548ae"),
    SnapshotFile("model.safetensors", 444_473_596, "9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154"),
)
"""Every file ``load_birefnet`` reads (``trust_remote_code`` runs the two ``.py`` files)."""


def default_store() -> Path:
    """``$FDANYONE_MODEL_DIR``, else :data:`DEFAULT_STORE`."""
    configured: str | None = os.environ.get("FDANYONE_MODEL_DIR")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_STORE


def snapshot_dir(store: Path) -> Path:
    """Where this revision's snapshot lives in ``store``: a directory named after the revision, so stores shared by
    checkouts on other pins keep one snapshot per revision."""
    return store / f"birefnet-{BIREFNET_REVISION[:12]}"


def resolve_snapshot(store: Path, override: Path | None = None) -> Path:
    """The snapshot directory to load: ``override`` when given, else :func:`snapshot_dir` of ``store``, else the flat
    ``<store>/birefnet`` that installs before the revision-named layout hold; the first that has every file at its size.

    Raises:
        FileNotFoundError: When neither layout holds the snapshot.
    """
    if override is not None:
        return override
    for candidate in (snapshot_dir(store), store / "birefnet"):
        if all((candidate / file.name).is_file() and (candidate / file.name).stat().st_size == file.size for file in BIREFNET_FILES):
            return candidate
    raise FileNotFoundError(
        f"no BiRefNet snapshot {BIREFNET_REVISION[:12]} under {store}: run `pixi run -e fdanyone-rerun _fdanyone-download`, "
        "or pass the snapshot directory (--model-dir)"
    )
