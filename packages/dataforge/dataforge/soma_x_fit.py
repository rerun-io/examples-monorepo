"""SOMA-X hands fitted to posed MANO hands: the GPU half of the SOMA-X ``hand_mesh`` layer (upstream ``tools/hand/mano2soma``).

SOMA-X's MANO identity backend takes the source's betas as the SOMA-X identity. Each posed MANO mesh, centred on its
wrist, is carried onto SOMA's hand topology by the backend's barycentric interpolator, and ``PoseInversion`` recovers
SOMA's joint rotations and root translation at ``soma_x.FIT_LOD``; the fit is then posed again at ``soma_x.LOD``.
``fit_error_mm`` is the median distance per vertex between the fitted mesh and the carried source mesh, without the
vertices that have no MANO correspondence (the wrist cut).

Importable only where SOMA-X and CUDA torch are installed (the ``dataforge-soma-x`` environments).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import simplecv
import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from jaxtyping import Float32, Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from simplecv.ops.mano.mano_np import MANOLayerNP
from soma.fitting.pose_inversion import PoseInversion  # pyrefly: ignore[missing-import]  # only in the dataforge-soma-x environments
from soma.hand import SOMAHandLayer  # pyrefly: ignore[missing-import]  # only in the dataforge-soma-x environments
from torch import Tensor

from dataforge import soma_x

SOMA_X_FILES: tuple[str, ...] = ("SOMA_neutral.npz", "SOMAHand.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "MANO/*", "LICENSE")
"""The pinned files the hand layers read."""
FIT_BATCH: int = 1024
"""Frames per PoseInversion call. The fit is bound by the host (kernels ran 27 % of a 256-frame batch's wall), so a bigger
batch pays the per-call overhead less often: 1024 fit one 1,158-frame episode 1.47x faster than 256 (smoke-100 profile)."""
MANO_JOINT_NAMES: tuple[str, ...] = (
    "Hand",
    "HandThumb1", "HandThumb2", "HandThumb3", "HandThumbEnd",
    "HandIndex2", "HandIndex3", "HandIndex4", "HandIndexEnd",
    "HandMiddle2", "HandMiddle3", "HandMiddle4", "HandMiddleEnd",
    "HandRing2", "HandRing3", "HandRing4", "HandRingEnd",
    "HandPinky2", "HandPinky3", "HandPinky4", "HandPinkyEnd",
)  # fmt: skip
"""The SOMA-X hand joint (without its ``Left``/``Right`` prefix) at each of MANO's 21 joints in OpenPose order: wrist, then
per finger the three joints from the knuckle out and the tip. SOMA's ``Index1``..``Pinky1`` are metacarpal joints MANO lacks."""


def mano_model(side: str) -> Path:
    """simplecv's MANO pickle for one side, fetched by simplecv on first use: the model the converters pose with."""
    path: Path = Path(simplecv.__file__).resolve().parent / "data" / f"MANO_{side.upper()}.pkl"
    if not path.is_file():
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


@dataclass(frozen=True, slots=True)
class Fitted:
    """SOMA-X fits of n posed hands of one shape, world metres."""

    rotations: Float32[ndarray, "n j 3"]
    """Absolute local axis-angle joint rotations (``soma_x.ROTATION_ENCODING``)."""
    root_translation: Float32[ndarray, "n 3"]
    """World translation that the XLO layer's ``pose`` takes."""
    vertices: Float32[ndarray, "n v 3"]
    """XLO vertices."""
    joints: Float32[ndarray, "n j 3"]
    """SOMA-X joints."""
    joint_rotations: Float32[ndarray, "n j 3 3"]
    """World rotation of each SOMA-X joint's frame."""
    fit_error_mm: Float32[ndarray, "n"]
    """Median distance per vertex between the fitted and the carried source mesh at ``soma_x.FIT_LOD``."""


class HandFitter:
    """MANO to SOMA-X for one side: the fit at ``soma_x.FIT_LOD``, the logged mesh at ``soma_x.LOD``."""

    def __init__(self, side: str, *, mano_model: Path, fix_left_shapedirs: bool, device: str = "cuda") -> None:
        """Build both layers and the inversion for one side.

        Args:
            side: ``left`` or ``right``.
            mano_model: The MANO pickle of that side the source poses its hands with.
            fix_left_shapedirs: Mirror x of the left model's shape directions, as sources posed with simplecv's
                ``fix_left_shapedirs`` do; ignored for the right hand.
            device: Torch device; the fit needs CUDA.
        """
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("SOMA-X fitting needs CUDA, and none is available")
        self.device: torch.device = torch.device(device)
        settings: dict[str, object] = {
            "data_root": str(soma_assets()),
            "hand_type": side,
            "device": device,
            "identity_model_type": "mano",
            "identity_model_kwargs": {"model_path": str(mano_model)},
            "correctives_model_path": None,
        }
        self.fit_layer: SOMAHandLayer = SOMAHandLayer(**settings, lod=soma_x.FIT_LOD).to(self.device)  # type: ignore[arg-type]
        self.xlo: SOMAHandLayer = SOMAHandLayer(**settings, lod=soma_x.LOD).to(self.device)  # type: ignore[arg-type]
        if fix_left_shapedirs and side == "left":
            for layer in (self.fit_layer, self.xlo):
                shapedirs = layer.identity_model._shapedirs
                assert isinstance(shapedirs, Tensor)  # a buffer: nn.Module's __getattr__ types it Tensor | Module
                shapedirs[:, 0, :] *= -1.0
        self.inversion: PoseInversion = PoseInversion(self.fit_layer, low_lod=False)
        names: list[str] = [str(name) for name in self.xlo.rig_data["joint_names"]]
        faces = self.xlo.faces
        assert isinstance(faces, Tensor)  # a buffer, as above
        self.skeleton: soma_x.HandSkeleton = soma_x.HandSkeleton(
            faces=faces.cpu().numpy().astype(np.uint32),
            parents=np.asarray(torch.as_tensor(self.xlo.joint_parent_ids).cpu().tolist(), dtype=np.int64),
            joint_names=tuple(names),
        )
        prefix: str = side.capitalize()
        self.mano_joints: list[int] = [names.index(prefix + name) for name in MANO_JOINT_NAMES]
        """SOMA-X joint index at each of MANO's 21 joints (``MANO_JOINT_NAMES``)."""
        excluded: object = self.fit_layer.excluded_vert_ids
        self.excluded: Tensor = torch.as_tensor([] if excluded is None else excluded, dtype=torch.long, device=self.device)
        """Fit-LOD vertices without a MANO correspondence (the wrist cut): the error median leaves them out."""

    def fit(self, betas: Float32[ndarray, "c"], vertices: Float32[ndarray, "n 778 3"], wrist: Float32[ndarray, "n 3"]) -> Fitted:
        """Fit SOMA-X to posed MANO hands that share one shape.

        Args:
            betas: Float32[ndarray, "c"] the MANO shape of every frame; it becomes the SOMA-X identity.
            vertices: Float32[ndarray, "n 778 3"] posed MANO vertices, world metres.
            wrist: Float32[ndarray, "n 3"] the MANO wrist joint of each frame, world metres; the fit runs centred on it.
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
            # XLO poses straight from the fit's matrices; the axis-angle form is only for the logged parameters, and the
            # matrices are rotations by construction (assume_valid skips scipy's per-matrix SVD: 14 % of the step's time).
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
