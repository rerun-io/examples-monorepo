"""The assets somafit's tests and the somafit-pkg check fit with: the MANO pickles and the pinned SOMA-X model files.

No pytest here: the somafit-pkg check (check_installed.py) imports it in an environment without the test tools.
"""

import os
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

MANO_DIR: Path = Path(os.environ.get("SOMAFIT_MANO_DIR", Path(__file__).resolve().parents[2] / "simplecv" / "simplecv" / "data"))
"""Where ``MANO_LEFT.pkl`` and ``MANO_RIGHT.pkl`` are: ``$SOMAFIT_MANO_DIR``, else simplecv's copy in this workspace (the
model dataforge's sources are posed with)."""
SOMA_X_REPO_ID: str = "nvidia/SOMA-X"
SOMA_X_REVISION: str = "f81a01796f652260ff930d5318d6c6b845a505ed"
"""The SOMA-X v0.3.0 revision dataforge's SOMA-X step pins (``dataforge.soma_x.SOMA_X_REVISION``)."""
SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMAHand.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "MANO/*", "LICENSE")
"""The files the hand layers read (``dataforge.soma_x_fit.SOMA_X_FILES``)."""


def mano_model(side: str) -> Path:
    """The MANO pickle of one side."""
    return MANO_DIR / f"MANO_{side.upper()}.pkl"


def soma_assets(*, download: bool = False) -> Path:
    """The pinned SOMA-X model directory from the Hugging Face cache; ``download`` fetches it when the cache lacks it.

    Raises:
        LocalEntryNotFoundError: The cache lacks the pinned revision and ``download`` is off.
    """
    try:
        return Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True))
    except LocalEntryNotFoundError:
        if not download:
            raise
        return Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES)))


def missing() -> list[str]:
    """The assets a fit needs that are not on this machine (the tests never download)."""
    absent: list[str] = [str(mano_model(side)) for side in ("left", "right") if not mano_model(side).is_file()]
    try:
        soma_assets()
    except LocalEntryNotFoundError:
        absent.append(f"{SOMA_X_REPO_ID}@{SOMA_X_REVISION[:12]} in the Hugging Face cache")
    return absent
