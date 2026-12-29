import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import rerun as rr
import trimesh
from scipy.spatial.transform import Rotation

from simtwin.adapter_form_hoi import FormHoiEpisodeData
from simtwin.blueprint import ROOT
from simtwin.paths import episode_small_layer, recording_id_for_episode
from simtwin.types import CompiledSceneManifest, PhysicsReport, RoomInventory, load_json_record

BIN = ROOT + "/objects/blue_trash_can"


def _remap_replay_path(raw: str) -> str | None:
    """Map physics replay.rrd entity paths onto the canonical /world/simtwin namespace."""
    norm: str = raw if raw.startswith("/") else "/" + raw
    if norm.startswith("/__") or norm == "/physics":
        return None
    if norm.startswith(ROOT + "/"):
        if norm.startswith(BIN + "/tracked") or norm == ROOT:
            return None
        return norm
    if norm == "/physics/bin_free/pose" or norm.startswith("/physics/bin_free/"):
        return BIN + "/sim_free"
    if norm == "/physics/bin_assisted/pose" or norm.startswith("/physics/bin_assisted/"):
        return BIN + "/sim_assisted"
    if norm == "/physics/bin_welded/pose":
        return BIN + "/sim_welded"
    if norm.startswith("/physics/labels/"):
        return ROOT + norm.removeprefix("/physics")
    if norm.startswith("/physics/contacts"):
        return ROOT + norm.removeprefix("/physics")
    if norm.startswith("/physics/metrics"):
        return ROOT + norm.removeprefix("/physics")
    if norm.startswith("/physics/bin_colliders"):
        suffix: str = norm.removeprefix("/physics/bin_colliders")
        return ROOT + "/colliders/blue_trash_can" + suffix
    if norm.startswith("/physics/person_colliders"):
        suffix = norm.removeprefix("/physics/person_colliders")
        return ROOT + "/colliders/person" + suffix
    return None


def room(rec: rr.RecordingStream, manifest: Path | None, inventory: Path | None = None) -> None:
    orange = [255, 145, 52, 105]
    if manifest is None:
        if inventory is not None and inventory.is_file():
            inv = load_json_record(RoomInventory, inventory)
            floor_mesh = trimesh.creation.box(extents=[10.0, 10.0, 0.04]).apply_translation([0.0, 0.0, -0.02])
            rec.log(
                f"{ROOT}/room/floor_standin",
                rr.Mesh3D(vertex_positions=floor_mesh.vertices, triangle_indices=floor_mesh.faces, albedo_factor=[90, 96, 104, 255]),
                rr.AnyValues(surface_origin="observed", design_id="floor", category="floor", movable=False),
                static=True,
            )
            cat_colors: dict[str, list[int]] = {
                "whiteboard": [225, 228, 232, 255],
                "curtain": [210, 206, 196, 255],
                "door": [205, 205, 202, 255],
                "wall_table": [175, 178, 182, 255],
                "workstation_desk": [185, 188, 192, 255],
                "office_chair": [55, 60, 68, 255],
                "wood_chair": [140, 95, 60, 255],
                "camera_tripod": [45, 48, 52, 255],
                "wet_floor_sign": [235, 205, 40, 255],
                "cardboard_box": [165, 130, 88, 255],
            }
            for item in inv.objects:
                ext = [max(0.05, item.bbox_max_m[k] - item.bbox_min_m[k]) for k in range(3)]
                ctr = [(item.bbox_max_m[k] + item.bbox_min_m[k]) * 0.5 for k in range(3)]
                mesh = trimesh.creation.box(extents=ext).apply_translation(ctr)
                col = cat_colors.get(item.category, [130, 145, 160, 255])
                rec.log(
                    f"{ROOT}/room/{item.object_id}",
                    rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=col),
                    rr.AnyValues(surface_origin=item.surface_origin, design_id=item.design_id, category=item.category, movable=item.movable),
                    static=True,
                )
                rec.log(
                    f"{ROOT}/colliders/{item.object_id}",
                    rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=orange),
                    static=True,
                )
            return
        for name, center, size in [("floor", [0, 0, -0.05], [5, 5, 0.1]), ("bench", [-1.8, 1, 0.3], [1, 0.6, 0.6])]:
            mesh = trimesh.creation.box(extents=size).apply_translation(center)
            for group, color in [("room", [95, 115, 134, 255]), ("colliders", orange)]:
                rec.log(
                    f"{ROOT}/{group}/{name}",
                    rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=color),
                    rr.AnyValues(surface_origin="standin", design_id=name, category=name, movable=False),
                    static=True,
                )
        return
    for obj in load_json_record(CompiledSceneManifest, manifest).instances:
        w, x, y, z = obj.pose_quat_wxyz
        pose = rr.Transform3D(translation=obj.pose_pos_m, rotation=rr.Quaternion(xyzw=[x, y, z, w]))
        for i, file in enumerate([obj.visual_mesh_path, *obj.collider_mesh_paths]):
            path = Path(file) if Path(file).is_absolute() else manifest.parent / file
            entity = ROOT + (f"/colliders/{obj.object_id}/{i}" if i else f"/room/{obj.object_id}")
            rec.log(
                entity,
                pose,
                rr.AnyValues(surface_origin=obj.surface_origin, design_id=obj.design_id, category=obj.category, movable=obj.movable),
                static=True,
            )
            if not i and path.suffix == ".glb":
                rec.log(entity, rr.Asset3D(path=path), static=True)
            else:
                mesh = trimesh.load_mesh(path)
                rec.log(
                    entity, rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=orange if i else None), static=True
                )


def write_layer(
    e: FormHoiEpisodeData,
    out: Path,
    manifest: Path | None = None,
    *,
    inventory: Path | None = None,
    person_track: Path | None = None,
    replay_rrd: Path | None = None,
    physics_report: Path | None = None,
) -> None:
    rec = rr.RecordingStream("dataforge", recording_id=recording_id_for_episode("form-hoi", e.episode_id))
    rec.save(out / "simtwin.rrd")
    t = e.room_frame.world_T_room
    rec.log(ROOT, rr.Transform3D(mat3x3=t[:3, :3], translation=t[:3, 3]), static=True)
    room(rec, manifest, inventory)
    person = person_track if person_track is not None else out / "person_track.rrd"
    replay = replay_rrd if replay_rrd is not None else out / "replay.rrd"
    free_pose = False
    free_mesh = False
    if person.exists():
        copied_person = False
        for c in rr.chunk.RrdReader(person).stream():
            raw_path = str(c.entity_path)
            if raw_path.startswith("/__"):
                continue
            dest = raw_path if raw_path.startswith(ROOT + "/") else ROOT + "/" + raw_path.removeprefix("/world/").lstrip("/")
            if not dest.startswith(ROOT + "/person/"):
                continue
            rec.send_chunks(c.with_entity_path(dest))
            copied_person = True
        if not copied_person:
            raise ValueError(f"No compatible person entities in {person}")
    if replay.exists():
        copied_replay = False
        for c in rr.chunk.RrdReader(replay).stream():
            dest = _remap_replay_path(str(c.entity_path))
            if dest is None:
                continue
            if dest == BIN + "/sim_free":
                names = c.to_record_batch().schema.names
                free_pose |= "Transform3D:translation" in names
                free_mesh |= any(n.startswith(("Asset3D:", "Mesh3D:")) for n in names)
            rec.send_chunks(c.with_entity_path(dest))
            copied_replay = True
        if not copied_replay:
            raise ValueError(f"No compatible replay entities in {replay}")
    if not person.exists():
        for c in rr.chunk.RrdReader(episode_small_layer(e.episode_id, "soma")).stream():
            name = str(c.entity_path).split("/")[-1]
            if name not in ("mesh", "joints"):
                continue
            dest = ROOT + "/person/" + name
            if c.is_static:
                rec.send_chunks(c.with_entity_path(dest))
                continue
            batch = c.to_record_batch()
            for frame, row in zip(batch.column("frame_index").to_pylist(), batch.column(batch.num_columns - 1), strict=True):
                rec.set_time("frame_index", sequence=frame)
                rec.set_time("video_time", duration=np.timedelta64(e.times_ns[frame], "ns"))
                if not row.is_valid:
                    rec.log(dest, rr.Clear())
                    continue
                pts = e.room_frame.to_room_points(row.values.flatten().to_numpy().reshape(-1, 3))
                rec.log(dest, rr.Mesh3D.from_fields(vertex_positions=pts) if name == "mesh" else rr.Points3D.from_fields(positions=pts))
    tracked = f"{ROOT}/objects/{e.object_id}/tracked"
    for c in rr.chunk.RrdReader(episode_small_layer(e.episode_id, "object_mesh")).stream():
        if c.is_static and str(c.entity_path).endswith("/mesh"):
            rec.send_chunks(c.with_entity_path(tracked))
            if free_pose and not free_mesh:
                blob = c.to_record_batch().column("Asset3D:blob")[0].values[0].values.to_numpy().tobytes()
                ghost = trimesh.load_mesh(BytesIO(blob), file_type="glb")
                rec.log(
                    BIN + "/sim_free",
                    rr.Mesh3D(vertex_positions=ghost.vertices, triangle_indices=ghost.faces, albedo_factor=[46, 232, 221, 110]),
                    static=True,
                )
    for c in rr.chunk.RrdReader(episode_small_layer(e.episode_id, "object_pose")).stream():
        if not str(c.entity_path).endswith("/" + e.object_id):
            continue
        batch = c.to_record_batch()
        frames = batch.column("frame_index").to_numpy()
        valid = e.pose_valid[frames]
        frames = frames[valid]
        if not len(frames):
            continue
        q = np.asarray(batch.column("Transform3D:quaternion").filter(valid).to_pylist()).reshape(-1, 4)
        xyz = np.asarray(batch.column("Transform3D:translation").filter(valid).to_pylist()).reshape(-1, 3)
        rotation = Rotation.from_matrix(e.room_frame.room_T_world[:3, :3]) * Rotation.from_quat(q)
        rec.send_columns(
            tracked,
            indexes=[
                rr.TimeColumn("frame_index", sequence=frames),
                rr.TimeColumn("video_time", duration=e.times_ns[frames].astype("timedelta64[ns]")),
            ],
            columns=rr.Transform3D.columns(translation=e.room_frame.to_room_points(xyz), quaternion=rotation.as_quat()),
        )
    report = physics_report if physics_report is not None else out / "physics_report.json"
    summary = str(load_json_record(PhysicsReport, report)) if report.exists() else "Physics pending"
    rec.log(ROOT + "/metrics/checks", rr.TextDocument(summary), static=True)
    rec.send_property("simtwin", rr.AnyValues(standin=manifest is None, replay=replay.exists()))
    rec.flush()
    rec.disconnect()


def merge(base: Path, out: Path) -> None:
    tmp = out / "combined.tmp.rrd"
    subprocess.run(["rerun", "rrd", "merge", "--output", tmp, base, out / "simtwin.rrd"], check=True)
    subprocess.run(["rerun", "rrd", "optimize", "--output", out / "merged.rrd", tmp], check=True)
    tmp.unlink()
    for file in ("simtwin.rrd", "merged.rrd"):
        subprocess.run(["rerun", "rrd", "stats", out / file], check=True)
