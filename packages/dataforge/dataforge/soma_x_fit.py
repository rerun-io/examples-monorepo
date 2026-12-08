"""SOMA-X hands fitted to MANO hands: the fit half of the SOMA-X ``hand_mesh`` layer (upstream ``tools/hand/mano2soma``).

The fit is ``somafit``: it poses MANO from the source's parameters and runs upstream py-soma-x's ``PoseInversion`` with
dataforge's settings, in Mojo on the GPU (CUDA, or the Apple GPU of a Mac build) or the CPU, inside an accuracy band of py-soma-x itself (``somafit.band``,
``somafit.upstream``). This module adds what the step needs around it: the pinned SOMA-X assets, the MANO model the
sources are posed with, and the skeleton the layer logs.

Importable only where SOMA-X and somafit are installed (the ``dataforge-soma-x`` environments).
"""

from pathlib import Path

import numpy as np
import simplecv
import somafit
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from somafit import Device, Side

from dataforge import soma_x

SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMAHand.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "MANO/*", "LICENSE")
"""The pinned files the hand layers read."""


def mano_model(side: Side) -> Path:
    """simplecv's MANO pickle for one side, fetched by simplecv on first use: the model the sources are posed with."""
    path: Path = Path(simplecv.__file__).resolve().parent / "data" / f"MANO_{side.upper()}.pkl"
    if not path.is_file():
        from simplecv.ops.mano.mano_np import MANOLayerNP  # only to fetch the pickle once

        MANOLayerNP(side=side, betas=np.zeros(10, dtype=np.float32), use_pca=False)  # type: ignore[arg-type]
    return path


def soma_assets() -> Path:
    """The pinned SOMA-X model directory: from the Hugging Face cache when it holds the pinned revision (no network call; it
    cost each fitter ~0.9 s), downloaded into it otherwise."""
    pinned: dict[str, object] = {"repo_id": soma_x.SOMA_X_REPO_ID, "revision": soma_x.SOMA_X_REVISION, "allow_patterns": list(SOMA_X_FILES)}
    try:
        return Path(snapshot_download(**pinned, local_files_only=True))  # type: ignore[arg-type]
    except LocalEntryNotFoundError:
        return Path(snapshot_download(**pinned))  # type: ignore[arg-type]


class HandFitter(somafit.HandFitter):
    """somafit's fitter for one side on the pinned assets, with the skeleton the ``hand_mesh`` layer logs."""

    def __init__(self, side: Side, *, mano_model: Path, fix_left_shapedirs: bool, device: Device = "gpu") -> None:
        """Build the fit of one side.

        Args:
            side: ``left`` or ``right``.
            mano_model: The MANO pickle of that side the source poses its hands with.
            fix_left_shapedirs: Mirror x of the left model's shape directions, as sources posed with simplecv's
                ``fix_left_shapedirs`` do; ignored for the right hand.
            device: ``gpu`` (somafit's GPU runtime: NVIDIA, or the Apple GPU of a Mac build) or ``cpu``.
        """
        super().__init__(side, mano_model=mano_model, soma_assets=soma_assets(), fix_left_shapedirs=fix_left_shapedirs, device=device)
        self.skeleton: soma_x.HandSkeleton = soma_x.HandSkeleton(faces=self.faces, parents=self.parents, joint_names=self.joint_names)
