"""Transfer a compiled shell between calibrated FORM-HOI captures."""

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import trimesh
from jaxtyping import Float64
from numpy import ndarray
from scipy.spatial.transform import Rotation
from serde import serde

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.coords import depth_k_from_rgb_k
from simtwin.paths import SECOND_EPISODE
from simtwin.room_evidence import Poses, align_rig, fuse
from simtwin.types import CompiledSceneManifest, PersonEvalReport, load_json_record, save_json_record

SHELL = {"room_floor", "room_ceiling", "wall_north", "wall_south", "wall_east", "wall_west", "curtain_01", "door_01"}


@dataclass
class Config:
    manifest: Path
    out: Path = Path("run_out/ep2")
    episode_id: str = SECOND_EPISODE


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ShellEval:
    source_episode: str
    episode_id: str
    target_room_T_source_room: list[list[float]]
    max_camera_residual_mm: float
    median_abs_depth_cm: float
    within_5cm_pct: float
    compared_pixels: int
    valid_pixels: int


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class TransferReport:
    shell: ShellEval
    person: PersonEvalReport
    changes: tuple[str, ...]


def room_transform(target: Poses, source: Poses) -> tuple[Float64[ndarray, "4 4"], float]:
    """Return target_T_source and the largest camera centre residual in mm."""
    aligned = align_rig(target, source)
    return aligned[0] @ np.linalg.inv(source[0]), float(np.linalg.norm((target - aligned)[:, :3, 3], axis=1).max() * 1000)


def main(config: Config) -> None:
    cv2.setNumThreads(2)
    scene = load_json_record(CompiledSceneManifest, config.manifest)
    source = load_form_hoi_episode(scene.episode_id)
    target = load_form_hoi_episode(config.episode_id)
    old = np.stack([np.asarray(scene.room_frame.room_T_world) @ source.camera_by_name(c.name).world_T_cam for c in target.cameras])
    new = np.stack([target.room_frame.to_room_pose(c.world_T_cam) for c in target.cameras])
    transform, residual = room_transform(new, old)
    instances = []
    meshes = []
    for item in scene.instances:
        if item.object_id not in SHELL:
            continue
        pose = np.eye(4)
        pose[:3, :3] = Rotation.from_quat(item.pose_quat_wxyz, scalar_first=True).as_matrix()
        pose[:3, 3] = item.pose_pos_m
        pose = transform @ pose
        path = config.manifest.resolve().parent / item.visual_mesh_path
        meshes.append(trimesh.load_mesh(path).apply_transform(pose))
        instances.append(
            replace(
                item,
                visual_mesh_path=str(path),
                collider_mesh_paths=(),
                pose_pos_m=tuple(pose[:3, 3].tolist()),
                pose_quat_wxyz=tuple(Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True).tolist()),
            )
        )
    if {item.object_id for item in instances} != SHELL:
        raise ValueError("Incomplete shell")
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    save_json_record(CompiledSceneManifest(target.episode_id, target.room_frame.to_record(), tuple(instances), {}), out / "compiled_manifest.json")
    mesh = trimesh.util.concatenate(meshes)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("Expected triangle meshes for shell depth evaluation")
    intersector = trimesh.ray.ray_triangle.RayMeshIntersector(mesh)
    errors = []
    valid = 0
    for camera, pose in zip(target.cameras, new, strict=True):
        _, depth, _ = fuse(target, camera.name, 16)
        # Uniform grid in each depth image. Keep furniture occlusions in the score.
        y, x = np.nonzero(np.isfinite(depth[::4, ::4]))
        x, y = x * 4, y * 4
        valid += len(x)
        rays = np.column_stack((x, y, np.ones(len(x)))) @ np.linalg.inv(depth_k_from_rgb_k(camera.K, camera.depth_scale)).T @ pose[:3, :3].T
        for start in range(0, len(x), 2048):
            batch = rays[start : start + 2048]
            hits, indices, _ = intersector.intersects_location(np.broadcast_to(pose[:3, 3], batch.shape), batch, multiple_hits=False)
            if len(indices):
                z = (hits - pose[:3, 3]) @ pose[:3, 2]
                errors.append(abs(z - depth[y[start + indices], x[start + indices]]))
    values = np.concatenate(errors)
    shell = ShellEval(
        source.episode_id,
        target.episode_id,
        transform.tolist(),
        residual,
        float(np.median(values) * 100),
        float((values <= 0.05).mean() * 100),
        len(values),
        valid,
    )
    save_json_record(shell, out / "shell_eval.json")
    person = load_json_record(PersonEvalReport, out / "person/person_metrics.json")
    if person.episode_id != target.episode_id:
        raise ValueError("Person and shell episodes differ")
    changes = (
        "simtwin/rerun_layer.py uses the metadata object ID for the pose suffix and tracked mesh and pose paths.",
        "simtwin/apis/build_layer.py passes the episode object ID to the blueprint.",
        "simtwin/blueprint.py uses that ID for the cut-away and camera overlays and omits bin physics and plots for other objects.",
        "simtwin/apis/transfer.py and tools/transfer.py select eight shell parts, compose their poses with the rig alignment and score depth.",
        "simtwin/page_gen.py adds the optional second episode section.",
        "tests/test_transfer.py checks alignment, blueprint paths and page output.",
    )
    save_json_record(TransferReport(shell, person, changes), out / "ep2_transfer.json")
