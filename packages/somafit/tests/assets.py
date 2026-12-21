"""The assets somafit's tests and the somafit-pkg check fit with: the MANO pickles, precomputed safetensors tables,
and (for dev/upstream reference tests) the pinned raw SOMA-X model files.

No pytest here: the somafit-pkg check (check_installed.py) imports it in an environment without the test tools.
"""

import os
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

from somafit.tables import TABLES_FILENAME, TABLES_REPO_ID, TABLES_REVISION

MANO_DIR: Path = Path(os.environ.get("SOMAFIT_MANO_DIR", Path(__file__).resolve().parents[2] / "simplecv" / "simplecv" / "data"))
"""Where ``MANO_LEFT.pkl`` and ``MANO_RIGHT.pkl`` are: ``$SOMAFIT_MANO_DIR``, else simplecv's copy in this workspace."""
SOMA_X_REPO_ID: str = "nvidia/SOMA-X"
SOMA_X_REVISION: str = "f81a01796f652260ff930d5318d6c6b845a505ed"
"""The SOMA-X v0.3.0 revision dataforge's SOMA-X step pins (``dataforge.soma_x.SOMA_X_REVISION``)."""
SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMAHand.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "MANO/*", "LICENSE")
"""The raw SOMA-X files needed only by the upstream reference tests and the offline table exporter."""


def mano_model(side: str) -> Path:
    """The MANO pickle of one side."""
    return MANO_DIR / f"MANO_{side.upper()}.pkl"


def soma_tables(*, download: bool = False) -> Path:
    """The pinned precomputed ``somafit_tables.safetensors`` path (``$SOMAFIT_TABLES``, else the Hugging Face cache)."""
    override: str | None = os.environ.get("SOMAFIT_TABLES")
    if override:
        return Path(override)
    try:
        return Path(hf_hub_download(TABLES_REPO_ID, filename=TABLES_FILENAME, revision=TABLES_REVISION, local_files_only=True))
    except LocalEntryNotFoundError:
        if not download:
            raise
        return Path(hf_hub_download(TABLES_REPO_ID, filename=TABLES_FILENAME, revision=TABLES_REVISION))


def soma_assets(*, download: bool = False) -> Path:
    """The pinned raw SOMA-X model directory (used only by upstream oracle tests and ``tools/export_tables.py``)."""
    try:
        return Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True))
    except LocalEntryNotFoundError:
        if not download:
            raise
        return Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES)))


def missing() -> list[str]:
    """The assets a fit/oracle test needs that are not on this machine (the tests never download)."""
    absent: list[str] = [str(mano_model(side)) for side in ("left", "right") if not mano_model(side).is_file()]
    try:
        soma_tables()
    except LocalEntryNotFoundError:
        absent.append(f"{TABLES_REPO_ID}@{TABLES_REVISION[:12]} in the Hugging Face cache")
    try:
        soma_assets()
    except LocalEntryNotFoundError:
        absent.append(f"{SOMA_X_REPO_ID}@{SOMA_X_REVISION[:12]} in the Hugging Face cache")
    return absent
