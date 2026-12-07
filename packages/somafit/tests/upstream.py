"""The fit somafit reproduces: py-soma-x's ``PoseInversion`` with the settings of dataforge's SOMA-X step (upstream
``tools/hand/mano2soma``). The reference of the accuracy band (``band``) and of the benchmark; test-only, outside the runtime package.

SOMA-X's MANO identity backend takes the source's betas as the SOMA-X identity. Each posed MANO mesh, centred on its
wrist, is carried onto SOMA's hand topology by the backend's barycentric interpolator, and ``PoseInversion`` recovers
SOMA's joint rotations and root translation at ``FIT_LOD``; the fit is then posed again at ``LOD``. ``fit_error_mm`` is
the median distance per vertex between the fitted mesh and the carried source mesh, without the vertices that have no
MANO correspondence (the wrist cut).
"""

import tempfile
from functools import cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from assets import mano_model
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from soma.fitting.pose_inversion import PoseInversion
from soma.hand import SOMAHandLayer
from soma.hand.mano import MANOLayer
from torch import Tensor

from somafit import FIT_LOD, LOD, Fitted, Side

TorchDevice = Literal["cpu", "cuda"]
"""Where py-soma-x runs."""
FIT_BATCH: int = 1024
"""Frames per PoseInversion call, as dataforge ran it."""


def soma_layers(
    side: Side, *, mano_model: Path, soma_assets: Path, fix_left_shapedirs: bool, device: TorchDevice
) -> tuple[SOMAHandLayer, SOMAHandLayer]:
    """py-soma-x's hand layers of one side at ``FIT_LOD`` and ``LOD`` on ``device``, with the MANO identity model and no
    correctives (dataforge's settings); x of the left model's shape directions mirrored when the source posed with
    ``fix_left_shapedirs``."""
    settings: dict[str, object] = {
        "data_root": str(soma_assets),
        "hand_type": side,
        "device": device,
        "identity_model_type": "mano",
        "identity_model_kwargs": {"model_path": str(mano_model)},
        "correctives_model_path": None,
    }
    fit_layer: SOMAHandLayer = SOMAHandLayer(**settings, lod=FIT_LOD).to(device)  # type: ignore[arg-type]
    xlo: SOMAHandLayer = SOMAHandLayer(**settings, lod=LOD).to(device)  # type: ignore[arg-type]
    if fix_left_shapedirs and side == "left":
        for layer in (fit_layer, xlo):
            shapedirs = layer.identity_model._shapedirs
            assert isinstance(shapedirs, Tensor)
            shapedirs[:, 0, :] *= -1.0
    return fit_layer, xlo


class UpstreamFitter:
    """MANO to SOMA-X for one side with py-soma-x itself: the fit at ``FIT_LOD``, the posed mesh at ``LOD``."""

    def __init__(self, side: Side, *, mano_model: Path, soma_assets: Path, fix_left_shapedirs: bool, device: TorchDevice = "cuda") -> None:
        """Build both layers and the inversion for one side (arguments as ``somafit.HandFitter``'s)."""
        self.device: torch.device = torch.device(device)
        self.fit_layer, self.xlo = soma_layers(
            side, mano_model=mano_model, soma_assets=soma_assets, fix_left_shapedirs=fix_left_shapedirs, device=device
        )
        self.inversion: PoseInversion = PoseInversion(self.fit_layer, low_lod=False)
        excluded: object = self.fit_layer.excluded_vert_ids
        self.excluded: Tensor = torch.as_tensor([] if excluded is None else excluded, dtype=torch.long, device=self.device)
        """Fit-LOD vertices without a MANO correspondence (the wrist cut): the error median leaves them out."""

    def fit(self, betas: Float32[ndarray, "c"], vertices: Float32[ndarray, "n 778 3"], wrist: Float32[ndarray, "n 3"]) -> Fitted:
        """Fit SOMA-X to posed MANO hands that share one shape.

        Args:
            betas: Float32[ndarray, "c"] the MANO shape of every frame, as ``somafit.HandFitter.fit``'s.
            vertices: Float32[ndarray, "n 778 3"] the posed MANO vertices per frame, world metres (the tests pose them with
                py-soma-x's MANO).
            wrist: Float32[ndarray, "n 3"] where MANO's wrist joint lands, world metres; the fit runs centred on it.
        """
        identity: Tensor = torch.as_tensor(betas[None], dtype=torch.float32, device=self.device)
        matrices: list[Tensor] = []
        translations: list[Float32[ndarray, "b 3"]] = []
        errors: list[Float32[ndarray, "b"]] = []
        with torch.no_grad():
            self.inversion.prepare_identity(identity)
            for start in range(0, len(vertices), FIT_BATCH):
                centre: Tensor = torch.as_tensor(wrist[start : start + FIT_BATCH], device=self.device)
                posed: Tensor = torch.as_tensor(vertices[start : start + FIT_BATCH], device=self.device)
                target: Tensor = self.fit_layer.identity_model._to_soma_interp(posed - centre[:, None])
                result: dict[str, Tensor] = self.inversion.fit(target, body_iters=0, finger_iters=0, full_iters=1, lie_iters=3)
                matrices.append(result["rotations"].float())
                translations.append((result["root_translation"] + centre).float().cpu().numpy())
                per_vertex: Tensor = result["per_vertex_error"]
                kept: Tensor = torch.ones(per_vertex.shape[1], dtype=torch.bool, device=self.device)
                kept[self.excluded] = False
                errors.append((per_vertex[:, kept].median(dim=1).values * 1000.0).float().cpu().numpy())
            rotation_matrices: Tensor = torch.cat(matrices)
            root_translation: Float32[ndarray, "n 3"] = np.concatenate(translations)
            self.xlo.prepare_identity(identity.expand(len(vertices), -1))
            posed_xlo: dict[str, Tensor] = self.xlo.pose(
                rotation_matrices, pose2rot=False, absolute_pose=True, global_translation=torch.as_tensor(root_translation, device=self.device)
            )
            as_matrices: Float64[ndarray, "n j 3 3"] = rotation_matrices.double().cpu().numpy()
            fitted_rotations: Float32[ndarray, "n j 3"] = (
                Rotation.from_matrix(as_matrices.reshape(-1, 3, 3), assume_valid=True).as_rotvec().reshape(*as_matrices.shape[:2], 3).astype(np.float32)
            )
        return Fitted(
            rotations=fitted_rotations,
            root_translation=root_translation,
            vertices=posed_xlo["vertices"].float().cpu().numpy(),
            joints=posed_xlo["joints"].float().cpu().numpy(),
            joint_rotations=posed_xlo["transforms"][..., :3, :3].float().cpu().numpy(),
            fit_error_mm=np.concatenate(errors),
        )


@cache
def _mano_root() -> tempfile.TemporaryDirectory[str]:
    """A py-soma-x data root holding the test MANO pickles (``<root>/MANO/MANO_<SIDE>.pkl``), removed at exit."""
    root = tempfile.TemporaryDirectory(prefix="somafit-mano-")
    (Path(root.name) / "MANO").mkdir()
    for side in ("left", "right"):
        (Path(root.name) / "MANO" / mano_model(side).name).symlink_to(mano_model(side))
    return root


@cache
def reference_layer(side: Side, fix_left_shapedirs: bool) -> MANOLayer:
    """Upstream py-soma-x's MANO rig (dense LBS on the CPU) of one side."""
    layer = MANOLayer(_mano_root().name, side, mode="dense")
    if fix_left_shapedirs and side == "left":
        shapedirs = layer._shapedirs
        assert isinstance(shapedirs, torch.Tensor)
        shapedirs[:, 0, :] *= -1.0
    return layer


def reference_pose(
    side: Side, fix_left_shapedirs: bool, betas: Float32[ndarray, "10"], rotations: Float32[ndarray, "n 16 3 3"], wrist: Float32[ndarray, "n 3"]
) -> tuple[Float32[ndarray, "n 778 3"], Float32[ndarray, "n 21 3"]]:
    """MANO posed by py-soma-x from somafit's convention (rotation matrices, world wrist)."""
    from somafit.mano import OPENPOSE_ORDER, SIMPLECV_TIPS

    layer = reference_layer(side, fix_left_shapedirs)
    with torch.no_grad():
        layer.prepare_identity(torch.as_tensor(betas[None]))
        posed: dict[str, torch.Tensor] = layer.pose(torch.as_tensor(rotations), pose2rot=False, global_translation=torch.as_tensor(wrist))
    vertices: Float32[ndarray, "n 778 3"] = posed["vertices"].numpy().astype(np.float32)
    joints: Float32[ndarray, "n 21 3"] = np.concatenate([posed["joints"].numpy(), vertices[:, list(SIMPLECV_TIPS)]], axis=1)[:, list(OPENPOSE_ORDER)]
    return vertices, joints.astype(np.float32)
