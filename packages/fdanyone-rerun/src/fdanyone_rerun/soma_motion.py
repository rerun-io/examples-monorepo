"""SOMA body motion -> the SMPL-X motion file ``--run.motion`` reads (``fdanyone_rerun.body_motion``).

Input: SOMA-X's own animation file (``soma.io.save_soma_npz``: FORM-HOI, GEM-X and the SOMA-X tools write it) and the main
camera. SOMA-X (``py-soma-x``) poses its mesh and carries it to SMPL-X's vertices with its published SMPL-X
correspondence, so joints whose rest poses differ need no hand-made table; its ``PoseInversion`` gives the first pose. Then one set of
neutral betas for the clip and every frame's pose are refined together on the SMPL-X model the pipeline poses (pose
correctives, hands at the mean).
"""

import copy
import dataclasses
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np
import torch
from jaxtyping import Float32, Float64, Int
from numpy import ndarray
from scipy.spatial.transform import Rotation, Slerp
from serde import SerdeError, serde
from serde.json import from_json, to_json
from simplecv.video_io import TorchCodecVideoReader
from torch import Tensor

from fdanyone.config import INFERENCE
from fdanyone.video import decode_canonical_clip
from fdanyone_rerun.body_motion import BodyMotionFile, SmplxTrack, check_pinhole, check_rigid

SOMA_X_REPO_ID: str = "nvidia/SOMA-X"
SOMA_X_REVISION: str = "f81a01796f652260ff930d5318d6c6b845a505ed"
"""SOMA-X v0.3.0 files: the revision dataforge.soma_x and selfcap_soma.assets pin (twins to merge)."""
SOMA_X_FILES: tuple[str, ...] = (
    "SOMA_neutral.npz", "SOMA_procedural_transforms.json", "SOMA_template_rig.usda", "correctives_model.pt", "MHR/*", "SMPLX/*", "LICENSE",
)  # fmt: skip
IdentityModel: TypeAlias = Literal["mhr", "soma", "smplx"]
IDENTITY_WIDTHS: dict[IdentityModel, int] = {"mhr": 45, "soma": 128, "smplx": 10}
"""The identity models we hold files for (smplx: neutral), and their coefficients."""
UNITS: dict[str, float] = {"meters": 1.0, "centimeters": 0.01, "millimeters": 0.001}
REGIONS: dict[str, tuple[int, ...]] = {
    "torso": (0, 3, 6, 9, 13, 14), "head": (12, 15, 22, 23, 24), "upper arms": (16, 17), "forearms": (18, 19), "palms": (20, 21), "fingers": tuple(range(25, 55)),
    "thighs": (1, 2), "shins": (4, 5), "feet": (7, 8, 10, 11),
}  # fmt: skip
"""SMPL-X joints whose skin makes each region (a vertex belongs to its heaviest joint)."""
FIT_WEIGHTS: dict[str, float] = {"fingers": 0.0, "head": 0.3}
"""Weight of a region's vertices in the fit (others 1): fingers stay at rest, and head shape differs between the models."""
MAX_BODY_ERROR_M: float = 0.05
"""A frame whose mean body error is above this is not a conversion: the input or its conventions are wrong."""
MAX_REGRESSOR_GAIN: float = 3.0
"""Keypoints whose regressor weights sum to more than this (absolute values) are not scored."""
MATRIX_TOLERANCE: float = 0.05
"""Largest entry of ``R R^T - I`` in the file (SOMA-X's own fits reach 0.014); the nearest rotation is taken."""
BETA_PRIOR: float = 1e-4
"""Pull of the shape coefficients to 0 (the residuals are metres, summed over the clip's mean vertex)."""
LENGTH_TOLERANCE_S: float = 0.1
"""A motion this much longer or shorter than the main video gets a warning (a few frames are cut at either end in practice)."""
RATE_TOLERANCE: float = 1e-3
"""How far (in source frames) a clip frame may lie from a source frame and still take it as it is."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class MainCamera:
    """The main video's camera in the SOMA file's world, one row, or one row per source frame."""

    K: Float64[ndarray, "n 3 3"]
    """Pinhole intrinsics, pixels of the upright full frame."""
    cam_T_world: Float64[ndarray, "n 4 4"]
    """A point of the SOMA file's world to the camera: OpenCV axes (x right, y down, z forward), metres."""
    up: Float64[ndarray, "3"] = field(default_factory=lambda: np.array([0.0, 1.0, 0.0]))
    """Up (against gravity) in the SOMA file's world."""

    def __post_init__(self) -> None:
        if not 0.5 < float(np.linalg.norm(self.up)) < 2.0:
            raise ValueError(f"up must be a direction of length 1, got {self.up.tolist()}")
        if not (len(self.K) and len(self.cam_T_world)):
            raise ValueError("K and cam_T_world need at least one row")
        check_pinhole(self.K, "K")
        check_rigid(self.cam_T_world, "cam_T_world")


@dataclass(frozen=True, slots=True)
class SomaMotion:
    """A SOMA-X body animation, checked."""

    poses: Float32[ndarray, "frames 77 3"]
    """Axis-angle per joint, radians: SOMA-X's 77 public joints (Root left out), in its order."""
    transl: Float32[ndarray, "frames 3"]
    """Hips position, metres."""
    identity_model: IdentityModel
    identity: Float32[ndarray, "c"]
    scale: Float32[ndarray, "s"] | None
    flexibles: Float32[ndarray, "frames 6"] | None
    """MHR's bone-length controls, per frame (FORM-HOI fits them per frame)."""
    global_scale: float
    absolute_pose: bool
    """Rotations relative to the parent joint's axes, not to the T-pose."""


@dataclass(frozen=True, slots=True)
class RegionError:
    """Distance between the converted body and the SOMA body, millimetres, over every vertex (or keypoint) and frame."""

    mean: float
    p95: float
    worst: float


@dataclass(frozen=True, slots=True)
class Conversion:
    """A converted motion and how well it fits."""

    file: BodyMotionFile
    vertices: dict[str, RegionError]
    """Per body region, on SMPL-X's vertices; ``body`` is all but the fingers."""
    keypoints: RegionError
    """The body keypoints 4DAnyone draws its skeletons from (MHR70), without the fingers and without the shoulder and hip
    centres: their regressor weighs skin vertices by up to +-200, so it shows millimetres of skin detail as centimetres."""
    jitter_mm: tuple[float, float]
    """Mean frame-to-frame change of keypoint velocity: SOMA body, converted body."""
    resampled: str
    """How the clip's frames were taken from the source."""
    target_vertices: Float32[ndarray, "frames 10475 3"]
    """The SOMA body on SMPL-X's vertices, in the output world."""


def read_soma_motion(path: Path) -> SomaMotion:
    """Read a SOMA-X animation ``.npz``.

    Raises:
        ValueError: When the file is not a SOMA-X body animation we can pose; the message names the file and the field.
    """
    try:
        return _checked_soma(path)
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"{path}: not a SOMA-X body animation: {error}") from error


def _checked_soma(path: Path) -> SomaMotion:
    from soma import SOMALayer  # noqa: F401 (a clear import error before any work)

    with np.load(path, allow_pickle=False) as npz:
        data: dict[str, ndarray] = {name: npz[name] for name in npz.files}
    missing: list[str] = [
        name for name in ("poses", "transl", "joint_names", "identity_model_type", "identity_coeffs", "rotation_repr", "absolute_pose", "unit") if name not in data
    ]
    if missing:
        raise ValueError(f"missing {', '.join(missing)} (write the file with soma.io.save_soma_npz)")
    if "hand_type" in data:
        raise ValueError("this is a hand animation (hand_type is set); a body animation is needed")
    named: str = str(data["identity_model_type"])
    model: IdentityModel | None = next((name for name in IDENTITY_WIDTHS if name == named), None)
    if model is None:
        raise ValueError(f"identity_model_type is {named!r}; supported: {', '.join(IDENTITY_WIDTHS)} (convert others with SOMA-X's tools/convert_identity_backend.py)")
    unit: str = str(data["unit"])
    if unit not in UNITS:
        raise ValueError(f"unit is {unit!r}; expected one of {', '.join(UNITS)}")
    representation: str = str(data["rotation_repr"])
    if representation not in ("rotvec", "matrix"):
        raise ValueError(f"rotation_repr is {representation!r}; expected rotvec or matrix")
    absolute: ndarray = data["absolute_pose"]
    if absolute.size != 1 or absolute.dtype.kind not in "biu" or absolute.item() not in (0, 1):
        raise ValueError(f"absolute_pose is {absolute.tolist()!r}; expected true or false")
    global_scale: ndarray = data.get("global_scale", np.ones(()))
    if global_scale.size != 1 or not (np.isfinite(global_scale).all() and (global_scale > 0).all()):
        raise ValueError(f"global_scale is {global_scale.tolist()!r}; expected one positive number")
    if model == "smplx" and "scale_params" in data and np.any(data["scale_params"]):
        raise ValueError("scale_params are set, but SOMA-X's smplx identity model takes none")
    if model != "mhr" and "bone_length_flexibles" in data and np.any(data["bone_length_flexibles"]):
        raise ValueError(f"bone_length_flexibles are set, but only the mhr identity model takes them, not {model}")
    names: list[str] = [str(name) for name in data["joint_names"]]
    poses: ndarray = data["poses"]
    if poses.ndim not in (3, 4) or poses.shape[1] != len(names) or poses.shape[2:] not in ((3,), (3, 3)) or (poses.ndim == 4) != (representation == "matrix"):
        raise ValueError(f"poses {poses.shape} do not fit {len(names)} joint_names and rotation_repr {representation!r}")
    if names and names[0] == "Root":
        if not np.allclose(poses[:, 0], np.eye(3) if poses.ndim == 4 else 0.0, atol=1e-4):
            raise ValueError("Root is not the identity, as SOMA-X defines it: put its rotation into Hips")
        names, poses = names[1:], poses[:, 1:]
    if tuple(names) != soma_joint_names():
        wrong: int = next((i for i, (a, b) in enumerate(zip(names, soma_joint_names(), strict=False)) if a != b), min(len(names), 77))
        raise ValueError(f"joint_names are not SOMA-X's 77 public joints in order (first difference at {wrong}, {len(names)} names)")
    frames: int = len(poses)
    transl: ndarray = data["transl"]
    if transl.shape != (frames, 3):
        raise ValueError(f"transl is {transl.shape}, expected ({frames}, 3)")
    if frames < 2 or not np.isfinite(poses).all() or not np.isfinite(transl).all():
        raise ValueError("poses and transl need at least two finite frames")
    if poses.ndim == 4:
        matrices: Float64[ndarray, "n 3 3"] = poses.reshape(-1, 3, 3).astype(np.float64)
        if np.abs(matrices @ matrices.transpose(0, 2, 1) - np.eye(3)).max() > MATRIX_TOLERANCE or (np.linalg.det(matrices) <= 0).any():
            raise ValueError("poses are not rotation matrices (they scale or mirror)")
        poses = Rotation.from_matrix(matrices).as_rotvec().reshape(frames, 77, 3)

    def constant(name: str, width: int | None) -> Float32[ndarray, "c"]:
        rows: ndarray = np.atleast_2d(data[name])
        if len(rows) not in (1, frames) or (width is not None and rows.shape[1] != width) or not np.isfinite(rows).all():
            raise ValueError(f"{name} is {data[name].shape}, expected (1 or {frames}, {width if width is not None else 'S'}), finite")
        if np.ptp(rows, axis=0).max() > 1e-4:
            raise ValueError(f"{name} changes over the clip: one person keeps one shape")
        return rows[0].astype(np.float32)

    if model == "mhr" and "scale_params" not in data:
        raise ValueError("missing scale_params (the mhr identity model needs its 68 body-part scales)")
    return SomaMotion(
        poses=poses.astype(np.float32),
        transl=(transl * UNITS[unit]).astype(np.float32),
        identity_model=model,
        identity=constant("identity_coeffs", IDENTITY_WIDTHS[model]),
        scale=constant("scale_params", 68 if model == "mhr" else None) if "scale_params" in data and model != "smplx" else None,
        flexibles=_flexibles(data["bone_length_flexibles"], frames) if model == "mhr" and "bone_length_flexibles" in data else None,
        global_scale=float(global_scale.item()),
        absolute_pose=bool(absolute.item()),
    )


def _flexibles(values: ndarray, frames: int) -> Float32[ndarray, "frames 6"]:
    rows: ndarray = np.atleast_2d(values)
    if rows.shape not in ((1, 6), (frames, 6)) or not np.isfinite(rows).all():
        raise ValueError(f"bone_length_flexibles is {values.shape}, expected (1 or {frames}, 6), finite")
    return np.broadcast_to(rows, (frames, 6)).astype(np.float32)


def soma_joint_names() -> tuple[str, ...]:
    """SOMA-X's 77 public joints, in the order of ``poses`` (its Root, always the identity, is not one of them)."""

    def finger(side: str, name: str, bones: int) -> list[str]:
        return [f"{side}Hand{name}{index}" for index in range(1, bones + 1)] + [f"{side}Hand{name}End"]

    def arm(side: str) -> list[str]:
        fingers: list[str] = finger(side, "Thumb", 3) + [bone for name in ("Index", "Middle", "Ring", "Pinky") for bone in finger(side, name, 4)]
        return [f"{side}Shoulder", f"{side}Arm", f"{side}ForeArm", f"{side}Hand", *fingers]

    def leg(side: str) -> list[str]:
        return [f"{side}{bone}" for bone in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd")]

    trunk: list[str] = ["Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "HeadEnd", "Jaw", "LeftEye", "RightEye"]
    return (*trunk, *arm("Left"), *arm("Right"), *leg("Left"), *leg("Right"))


def read_main_camera(path: Path) -> MainCamera:
    """Read a camera file (:class:`MainCamera` as JSON).

    Raises:
        ValueError: When the file is not in the format.
    """
    try:
        return from_json(MainCamera, path.read_text(encoding="utf-8"))
    except (OSError, SerdeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"{path}: not a camera file: {error}") from error


def _rows_at(rows: Float64[ndarray, "n ..."], source_frames: int, at: Float64[ndarray, "frames"], name: str) -> ndarray:
    """A camera's rows at the source positions ``at``: the one row, or the nearest per-frame row (of two equally near ones the
    earlier, as the video's frames are taken)."""
    if len(rows) not in (1, source_frames):
        raise ValueError(f"the camera has {len(rows)} {name} rows; expected 1 or the motion's {source_frames}")
    return np.repeat(rows, len(at), axis=0) if len(rows) == 1 else rows[np.ceil(at - 0.5 - 1e-6).astype(np.int64)]


def resample(motion: SomaMotion, at: Float64[ndarray, "frames"]) -> tuple[SomaMotion, bool]:
    """The motion at the source positions ``at`` (in frames), and whether any position lies between two frames (rotations
    then turn along the shortest arc, the translation is linear)."""
    nearest: ndarray = np.rint(at).astype(np.int64)
    if np.abs(at - nearest).max() <= RATE_TOLERANCE:
        flexibles = None if motion.flexibles is None else motion.flexibles[nearest]
        return dataclasses.replace(motion, poses=motion.poses[nearest], transl=motion.transl[nearest], flexibles=flexibles), False
    index: ndarray = np.arange(len(motion.poses))
    poses: ndarray = np.stack([Slerp(index, Rotation.from_rotvec(motion.poses[:, joint]))(at).as_rotvec() for joint in range(motion.poses.shape[1])], axis=1)

    def linear(rows: ndarray) -> Float32[ndarray, "frames c"]:
        return np.stack([np.interp(at, index, rows[:, axis]) for axis in range(rows.shape[1])], axis=1).astype(np.float32)

    flexibles = None if motion.flexibles is None else linear(motion.flexibles)
    return dataclasses.replace(motion, poses=poses.astype(np.float32), transl=linear(motion.transl), flexibles=flexibles), True


@dataclass(frozen=True, slots=True)
class ClipPictures:
    """The pictures a run takes from its main video."""

    fps: Fraction
    """The clip's rate."""
    times: Float64[ndarray, "frames"]
    """When each picture was taken, seconds from the video's first frame."""
    video_seconds: float
    """The whole video's length."""


def clip_pictures(video: Path, start_time: float) -> ClipPictures:
    """The pictures ``fdanyone-run --run.video <video> --run.start-time <start_time>`` takes, from the run's own decoder: a
    picture can lie up to half a frame from its nominal ``start_time + k / fps``, and the body must be the one in the picture."""
    clip = decode_canonical_clip(video, num_frames=INFERENCE.num_frames, start_time=start_time, device="cpu")
    with TorchCodecVideoReader(video, device="cpu", seek_mode="exact") as reader:
        origin: float = float(reader.get_frames_in_range_with_pts(0, 1)[1][0])
        seconds: float = len(reader) / float(reader.fps)
    return ClipPictures(fps=clip.fps, times=np.array([float(frame.source_timestamp) for frame in clip.frames]) - origin, video_seconds=seconds)


def rate_notes(frames: int, source_fps: Fraction, video_seconds: float, *, assumed: bool) -> list[str]:
    """What a person must see about the frame rate, which the SOMA file does not hold: that it was assumed, and that the motion
    is not as long as the main video (as a wrong rate makes it)."""
    seconds: float = frames / float(source_fps)
    notes: list[str] = []
    if assumed:
        notes.append(f"NOTE: the SOMA file holds no frame rate; {float(source_fps):g} frames/s is ASSUMED. Give the true one with --source-fps")
    if abs(seconds - video_seconds) > LENGTH_TOLERANCE_S:
        notes.append(
            f"WARNING: the motion lasts {seconds:.2f} s at {float(source_fps):g} frames/s, the main video {video_seconds:.2f} s; "
            f"they would be equally long at {frames / video_seconds:.2f} frames/s. Check --source-fps"
        )
    return notes


def soma_assets() -> Path:
    """The pinned SOMA-X files, from the Hugging Face cache; downloaded on a miss."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        root = Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES), local_files_only=True))
        if (root / "SMPLX" / "SOMA_wrap.obj").exists() and (root / "MHR" / "SOMA_wrap_lod1.obj").exists():
            return root
    except LocalEntryNotFoundError:
        pass
    return Path(snapshot_download(SOMA_X_REPO_ID, revision=SOMA_X_REVISION, allow_patterns=list(SOMA_X_FILES)))


def _soma_on_smplx(motion: SomaMotion, smplx_model: Path, device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    """The SOMA body on SMPL-X's vertices, and a first SMPL-X pose: ``(vertices [f, 10475, 3], rotations [f, 55, 3, 3],
    pelvis translation)``, from SOMA-X's correspondence and its pose inversion."""
    from soma.body import SOMALayer
    from soma.fitting.pose_inversion import PoseInversion
    from soma.smpl import create_smpl_family_layer
    from soma.smpl.transfer import SMPLFamilyTopologyBridge

    assets: Path = soma_assets()
    own: dict[str, object] | None = {"model_path": smplx_model, "num_betas": 10} if motion.identity_model == "smplx" else None
    layer = SOMALayer(data_root=assets, device=device, identity_model_type=motion.identity_model, identity_model_kwargs=own, lod="mid")
    layer.requires_grad_(False)

    target = create_smpl_family_layer("smplx", assets, device=device, model_path=smplx_model)
    bridge = SMPLFamilyTopologyBridge(layer, target)
    vertices: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, len(motion.poses), 64):
            chunk = slice(start, start + 64)
            bones: Tensor | None = None if motion.flexibles is None else torch.from_numpy(motion.flexibles[chunk].copy()).to(device)
            if start == 0 or bones is not None:
                rows: int = 1 if bones is None else len(bones)
                layer.prepare_identity(
                    torch.from_numpy(motion.identity).to(device).expand(rows, -1),
                    scale_params=None if motion.scale is None else torch.from_numpy(motion.scale).to(device).expand(rows, -1),
                    global_scale=motion.global_scale,
                    kwargs=None if bones is None else {"bone_length_flexibles": bones},
                )
            posed = layer.pose(
                torch.from_numpy(motion.poses[chunk]).to(device),
                transl=torch.from_numpy(motion.transl[chunk]).to(device),
                absolute_pose=motion.absolute_pose,
            )
            vertices.append(bridge(posed["vertices"]).float())
        moved: Tensor = torch.cat(vertices)
        inversion = PoseInversion(target, low_lod=False)
        inversion.prepare_identity(torch.zeros(1, 10, device=device))
        fit = inversion.fit(moved, batch_size=64)
    return moved, fit["rotations"], fit["root_translation"]


def _axis_angle(rotations: Float64[ndarray, "frames joints 3 3"]) -> Float64[ndarray, "frames joints 3"]:
    """Rotation vectors that do not jump by a whole turn between frames."""
    frames, joints = rotations.shape[:2]
    vectors: Float64[ndarray, "frames joints 3"] = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec().reshape(frames, joints, 3)
    for frame in range(1, frames):
        before: Float64[ndarray, "joints 3"] = vectors[frame - 1]
        angle: Float64[ndarray, "joints 1"] = np.linalg.norm(vectors[frame], axis=1, keepdims=True)
        length: Float64[ndarray, "joints 1"] = np.linalg.norm(before, axis=1, keepdims=True)
        # Near the identity a rotation has no axis of its own: it keeps the last one, and with it the whole turns made.
        tiny: ndarray = angle < 1e-6
        axis: Float64[ndarray, "joints 3"] = np.where(tiny, before / np.maximum(length, 1e-12), vectors[frame] / np.maximum(angle, 1e-12))
        turns: Float64[ndarray, "joints 1"] = np.rint(((before * axis).sum(axis=1, keepdims=True) - angle) / (2.0 * np.pi))
        vectors[frame] = np.where(turns != 0, axis * (angle + 2.0 * np.pi * turns), vectors[frame])
    return vectors


class _SmplxBody:
    """GVHMR's SMPL-X (neutral, 10 betas, mean hands, pose correctives) with rotation matrices as input."""

    def __init__(self, gvhmr_root: Path, device: torch.device) -> None:
        from fdanyone.skeleton.pipeline import _gvhmr_geometry_context

        with _gvhmr_geometry_context(gvhmr_root):
            from hmr4d.utils.smplx_utils import make_smplx  # pyrefly: ignore[missing-import]

            body = make_smplx("supermotion").to(device).eval()
        model = body.bm
        model.requires_grad_(False)
        self.template: Tensor = model.v_template
        self.shapedirs: Tensor = model.shapedirs[:, :, :10]
        self.posedirs: Tensor = model.posedirs
        self.regressor: Tensor = model.J_regressor
        self.weights: Tensor = model.lbs_weights
        self.parents: list[int] = model.parents.tolist()
        self.joint_template: Tensor = self.regressor @ self.template
        self.joint_dirs: Tensor = torch.einsum("jv,vck->jck", self.regressor, self.shapedirs)
        """Every rest joint is ``joint_template + joint_dirs @ betas``."""
        mean: Tensor = model.pose_mean.reshape(-1, 3)
        self.rest: Tensor = torch.from_numpy(Rotation.from_rotvec(mean.cpu().numpy()).as_matrix()).float().to(device)
        """Every joint's rotation at zero parameters: the mean hands."""

    def subset(self, vertices: Tensor) -> "_SmplxBody":
        """The same body with only ``vertices`` (indices) skinned."""
        part: _SmplxBody = copy.copy(self)
        rows: Tensor = (vertices[:, None] * 3 + torch.arange(3, device=vertices.device)).flatten()
        part.template, part.shapedirs, part.weights, part.posedirs = self.template[vertices], self.shapedirs[vertices], self.weights[vertices], self.posedirs[:, rows]
        return part

    def vertices(self, betas: Tensor, rotations: Tensor, transl: Tensor) -> Tensor:
        """``rotations``: pelvis and joints 1-21, ``[f, 22, 3, 3]``."""
        frames: int = rotations.shape[0]
        full: Tensor = torch.cat([rotations, self.rest[22:].expand(frames, -1, -1, -1)], dim=1)
        shaped: Tensor = self.template + self.shapedirs @ betas
        joints: Tensor = self.joint_template + self.joint_dirs @ betas
        eye: Tensor = torch.eye(3, device=full.device)
        posed: Tensor = shaped + ((full[:, 1:] - eye).reshape(frames, -1) @ self.posedirs).reshape(frames, -1, 3)
        world: list[Tensor] = [full[:, 0]]
        origin: list[Tensor] = [joints[0].expand(frames, 3)]
        for joint in range(1, len(self.parents)):
            parent: int = self.parents[joint]
            world.append(world[parent] @ full[:, joint])
            origin.append(origin[parent] + (world[parent] @ (joints[joint] - joints[parent])))
        turn: Tensor = torch.stack(world, dim=1)
        shift: Tensor = torch.stack(origin, dim=1) - (turn @ joints[None, :, :, None])[..., 0]
        blended: Tensor = (self.weights @ turn.reshape(frames, -1, 9)).reshape(frames, -1, 3, 3)
        return (blended @ posed[..., None])[..., 0] + self.weights @ shift + transl[:, None]


def _skew(vectors: Float32[Tensor, "*batch 3"]) -> Float32[Tensor, "*batch 3 3"]:
    x, y, z = vectors.unbind(-1)
    zero: Tensor = torch.zeros_like(x)
    return torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).unflatten(-1, (3, 3))


@dataclass(frozen=True, slots=True)
class _Residuals:
    """What the fit compares: weighted skin vertices and the drawn body keypoints."""

    body: _SmplxBody
    """SMPL-X with only the compared vertices."""
    scale: Float32[Tensor, "v 1"]
    """Square root of each vertex's share."""
    keypoints: Float32[Tensor, "k v"]
    """The keypoint regressor on those vertices, scaled alike."""

    def of(self, vertices: Float32[Tensor, "*batch v 3"]) -> Float32[Tensor, "*batch n"]:
        """Vertices (or vertex differences) as one residual vector per frame."""
        return torch.cat([vertices * self.scale, self.keypoints @ vertices], dim=-2).flatten(-2)


def _solve(
    parts: _Residuals, target: Float32[Tensor, "f v 3"], rotations: Float32[Tensor, "f 22 3 3"], transl: Float32[Tensor, "f 3"], steps: int
) -> tuple[Float32[Tensor, "10"], Float32[Tensor, "f 22 3 3"], Float32[Tensor, "f 3"]]:
    """Damped Gauss-Newton over every frame's 22 rotations and translation and the clip's one shape together: a frame's
    unknowns only meet the others' through the shape, so each step solves 69 per frame and 10 shared (Schur complement)."""
    device: torch.device = target.device
    betas: Tensor = torch.zeros(10, device=device)
    eye: Tensor = torch.eye(3, device=device)

    def frame_residual(unknowns: Tensor, rotation: Tensor, shift: Tensor) -> Tensor:
        turned: Tensor = rotation @ (eye + _skew(unknowns[:66].unflatten(0, (22, 3))))
        return parts.of(parts.body.vertices(unknowns[69:], turned[None], (shift + unknowns[66:69])[None])[0])

    def cost(shape: Tensor, rotation: Tensor, shift: Tensor) -> float:
        return float(parts.of(parts.body.vertices(shape, rotation, shift) - target).square().sum() + BETA_PRIOR * shape.square().sum())

    jacobian = torch.func.vmap(torch.func.jacfwd(frame_residual), in_dims=(None, 0, 0))
    damping: float = 1e-3
    current: float = cost(betas, rotations, transl)
    for _ in range(steps):
        zero: Tensor = torch.cat([torch.zeros(69, device=device), betas])
        blocks: list[Tensor] = []
        slopes: list[Tensor] = []
        for start in range(0, len(target), 16):
            chunk = slice(start, start + 16)
            J: Tensor = jacobian(zero, rotations[chunk], transl[chunk])
            gap: Tensor = parts.of(parts.body.vertices(betas, rotations[chunk], transl[chunk]) - target[chunk])
            blocks.append((J.mT @ J).double())
            slopes.append((J.mT @ gap[..., None])[..., 0].double())
        H, g = torch.cat(blocks), torch.cat(slopes)
        while True:
            A: Tensor = H[:, :69, :69] + damping * torch.diag_embed(H[:, :69, :69].diagonal(dim1=1, dim2=2) + 1e-9)
            B, C = H[:, :69, 69:], H[:, 69:, 69:].sum(0) + BETA_PRIOR * torch.eye(10, device=device)
            solved: Tensor = torch.linalg.solve(A, torch.cat([B, g[:, :69, None]], dim=2))
            step_shape: Tensor = -torch.linalg.solve(
                C - (B.mT @ solved[..., :10]).sum(0), g[:, 69:].sum(0) + BETA_PRIOR * betas.double() - (B.mT @ solved[..., 10:]).sum(0)[:, 0]
            )
            step: Tensor = (-solved[..., 10] - solved[..., :10] @ step_shape).float()
            turn: Tensor = torch.linalg.matrix_exp(_skew(step[:, :66].unflatten(1, (22, 3))))
            trial = (betas + step_shape.float(), rotations @ turn, transl + step[:, 66:])
            reached: float = cost(*trial)
            if reached < current or damping > 1e4:
                break
            damping *= 10.0
        if reached >= current:
            break
        gain: float = 1.0 - reached / current
        betas, rotations, transl = trial
        current, damping = reached, max(damping / 10.0, 1e-7)
        if gain < 1e-5:
            break
    U, _, V = torch.linalg.svd(rotations.double())  # float steps drift off the rotations by a few 1e-6
    return betas, (U @ V).float(), transl


def convert(
    motion: SomaMotion,
    camera: MainCamera,
    *,
    source_fps: Fraction,
    clip_fps: Fraction,
    start_time: float = 0.0,
    times: Float64[ndarray, "frames"] | None = None,
    gvhmr_root: Path,
    regressor: Path,
    steps: int = 30,
    device: str | None = None,
    report: Callable[[str], None] = print,
) -> Conversion:
    """Convert a SOMA motion to a motion file for a run's clip.

    Args:
        motion: The SOMA animation; its frame 0 is the main video at 0 s.
        camera: The main video's camera in the animation's world.
        source_fps: The animation's frame rate.
        clip_fps: The run's clip rate (``fdanyone.video.choose_canonical_fps`` of the main video's rate).
        start_time: The run's ``start_time``, seconds.
        times: When the clip's pictures were taken, seconds from the main video's first frame (:func:`clip_pictures`). None:
            ``start_time + k / clip_fps``, which is the same when that falls on the video's frames.
        gvhmr_root: GVHMR's tree (``fdanyone_rerun.assets.gvhmr_root``): the SMPL-X model the pipeline poses.
        regressor: The MHR70 keypoint regressor (``fdanyone.assets.MHR70_REGRESSOR``).
        steps: Gauss-Newton steps at most.
        device: Torch device; None: the GPU when there is one.
        report: Gets the progress lines.

    Raises:
        ValueError: When the motion does not cover the clip, or the result is not the same body.
    """
    from fdanyone.skeleton.keypoints import KEYPOINT_NAMES
    from fdanyone.skeleton.pipeline import _load_regressor

    where: torch.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
    source_frames: int = len(motion.poses)
    frames: int = INFERENCE.num_frames
    if source_fps <= 0 or clip_fps <= 0:
        raise ValueError(f"frame rates must be positive, got source {source_fps}, clip {clip_fps}")
    if times is not None and len(times) != frames:
        raise ValueError(f"times has {len(times)} rows, a clip has {frames} pictures")
    nominal: list[float] = [float((Fraction(str(start_time)) + Fraction(k) / clip_fps) * source_fps) for k in range(frames)]
    at: Float64[ndarray, "frames"] = np.array(nominal) if times is None else times * float(source_fps)
    last: float = (source_frames - 1) / float(source_fps)
    end: float = at[-1] / float(source_fps)
    report(f"[soma-motion] SOMA motion: {source_frames} frames at {float(source_fps):g} frames/s = 0.00 to {last:.2f} s")
    report(f"[soma-motion] the clip:    {frames} frames at {float(clip_fps):g} frames/s = {at[0] / float(source_fps):.2f} to {end:.2f} s of the main video")
    if not at[0] >= 0 or not at[-1] <= source_frames - 1 + RATE_TOLERANCE or (np.diff(at) < 0).any():
        raise ValueError(
            f"the motion does not cover the clip: it has {source_frames} frames at {float(source_fps):g} frames/s (0.00 to {last:.2f} s), "
            f"the clip needs {at[0] / float(source_fps):.2f} to {end:.2f} s"
        )
    at = np.minimum(at, source_frames - 1)
    K: Float64[ndarray, "frames 3 3"] = _rows_at(camera.K, source_frames, at, "K")
    cam_T_world: Float64[ndarray, "frames 4 4"] = _rows_at(camera.cam_T_world, source_frames, at, "cam_T_world")
    clip_motion, between = resample(motion, at)
    rate: str = f"source {source_fps} frames/s, clip {clip_fps} frames/s, from source frame {at[0]:.2f}"
    how: str = f"resampled between frames ({rate})" if between else f"source frames taken as they are ({rate})"
    report(f"[soma-motion] {how}")

    started: float = time.perf_counter()
    model: Path = gvhmr_root / "inputs/checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz"
    target, first, first_transl = _soma_on_smplx(clip_motion, model, where)
    # The output world: the source's, turned so that up is +Y.
    turn: Rotation = Rotation.align_vectors([[0.0, 1.0, 0.0]], [camera.up / np.linalg.norm(camera.up)])[0]
    yup: Tensor = torch.from_numpy(turn.as_matrix()).float().to(where)
    target = target @ yup.T
    body = _SmplxBody(gvhmr_root, where)
    owner: Tensor = body.weights.argmax(dim=1)
    region: dict[str, Tensor] = {name: torch.isin(owner, torch.tensor(joints, device=where)) for name, joints in REGIONS.items()}
    weight: Tensor = torch.ones(len(owner), device=where)
    for name, value in FIT_WEIGHTS.items():
        weight[region[name]] = value
    support, share, _ = _load_regressor(regressor, where)
    fingers: Tensor = torch.tensor([any(part in name for part in ("thumb", "index", "middle", "ring", "pinky")) for name in KEYPOINT_NAMES], device=where)
    body_points: Tensor = ~fingers & (share.abs().sum(dim=1) < MAX_REGRESSOR_GAIN)

    def keypoints(vertices: Tensor) -> Tensor:
        return (vertices[:, support] * share[None, :, :, None]).sum(dim=2)[:, body_points]

    rotations: Tensor = first[:, :22].float().clone()
    rotations[:, 0] = yup @ rotations[:, 0]
    scored: Tensor = torch.zeros(len(owner), dtype=torch.bool, device=where)
    scored[::4] = True  # a quarter of the skin is ~2,600 vertices: 69 unknowns a frame need no more
    scored &= weight > 0
    scored[support[body_points].flatten()] = True
    chosen: Tensor = scored.nonzero()[:, 0]
    place: Tensor = torch.full((len(owner),), -1, device=where).index_put_((chosen,), torch.arange(len(chosen), device=where))
    regress: Tensor = torch.zeros((int(body_points.sum()), len(chosen)), device=where)
    regress.scatter_add_(1, place[support[body_points]], share[body_points])
    part: _SmplxBody = body.subset(chosen)
    parts = _Residuals(part, (weight[chosen] / weight[chosen].sum()).sqrt()[:, None], regress / len(regress) ** 0.5)
    with torch.no_grad():
        shift: Tensor = (target[:, chosen] - part.vertices(torch.zeros(10, device=where), rotations, torch.zeros((frames, 3), device=where))).mean(1)
        betas, rotations, transl = _solve(parts, target[:, chosen], rotations, shift, steps)
    seconds: float = time.perf_counter() - started
    with torch.no_grad():
        vectors: Float64[ndarray, "frames 22 3"] = _axis_angle(rotations.double().cpu().numpy())
        world = SmplxTrack(
            betas=np.repeat(betas.cpu().numpy()[None], frames, axis=0).astype(np.float32),
            body_pose=vectors[:, 1:].reshape(frames, 63).astype(np.float32),
            global_orient=vectors[:, 0].astype(np.float32),
            transl=transl.cpu().numpy().astype(np.float32),
        )
        made: Tensor = body.vertices(betas, rotations, transl)
        distance: Tensor = (made - target).norm(dim=-1) * 1000.0
        errors: dict[str, RegionError] = {"body": _error(distance[:, ~region["fingers"]]), **{name: _error(distance[:, mask]) for name, mask in region.items()}}
        made_points, target_points = keypoints(made), keypoints(target)
        jitter: tuple[float, float] = (_jitter(target_points), _jitter(made_points))
    _check_fit(distance[:, ~region["fingers"]].mean(dim=1).double().cpu().numpy())
    cam_T_yup: Float64[ndarray, "frames 4 4"] = cam_T_world.copy()
    cam_T_yup[:, :3, :3] = cam_T_world[:, :3, :3] @ turn.as_matrix().T
    result = Conversion(
        file=BodyMotionFile(
            format="fdanyone.smplx-motion.v1",
            fps=f"{clip_fps.numerator}/{clip_fps.denominator}",
            world=world,
            camera_K=K.astype(np.float32),
            cam_T_world=cam_T_yup.astype(np.float32),
            source="SOMA-X",
        ),
        vertices=errors,
        keypoints=_error((made_points - target_points).norm(dim=-1) * 1000.0),
        jitter_mm=jitter,
        resampled=how,
        target_vertices=target.cpu().numpy(),
    )
    report(f"[soma-motion] fitted {frames} frames in {seconds:.1f} s; betas {' '.join(f'{beta:.2f}' for beta in world.betas[0])}")
    report("[soma-motion] error, mm        mean    p95  worst")
    for name, error in (("keypoints", result.keypoints), *result.vertices.items()):
        report(f"[soma-motion] {name:<14} {error.mean:6.1f} {error.p95:6.1f} {error.worst:6.1f}")
    report(f"[soma-motion] keypoint jitter, mm/frame^2: SOMA {jitter[0]:.2f}, converted {jitter[1]:.2f}")
    return result


def _check_fit(errors_mm: Float64[ndarray, "frames"]) -> None:
    """Refuse a result that is not the same body in any one frame (each frame's mean body error, millimetres)."""
    bad: Int[ndarray, "n"] = np.flatnonzero(~(errors_mm <= MAX_BODY_ERROR_M * 1000.0))
    if len(bad):
        raise ValueError(
            f"the converted body is {errors_mm[bad[0]]:.0f} mm off on average in clip frame {bad[0]} ({len(bad)} of {len(errors_mm)} frames are bad): "
            "the SOMA file's rotations, units or identity do not mean what it says"
        )


def _error(distance: Float32[Tensor, "frames n"]) -> RegionError:
    flat: Tensor = distance.flatten()
    return RegionError(float(flat.mean()), float(flat.kthvalue(max(1, int(0.95 * flat.numel()))).values), float(flat.max()))


def _jitter(points: Float32[Tensor, "frames n 3"]) -> float:
    return float((points[2:] - 2 * points[1:-1] + points[:-2]).norm(dim=-1).mean() * 1000.0)


def write_conversion(conversion: Conversion, path: Path) -> None:
    """Write the motion file ``--run.motion`` reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_json(conversion.file), encoding="utf-8")
