import subprocess
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import rerun as rr
import trimesh
from scipy.spatial.transform import Rotation

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.coords import rotmat_to_quat_wxyz
from simtwin.paths import episode_small_layer
from simtwin.physics import RimGrip, bin_parts, capsules, compile_scene, vec
from simtwin.types import BinReplayReport, CompiledSceneManifest, PhysicsReport, RoomInventory, load_json_record, save_json_record
from simtwin.verify_physics import repair, repair_notes, settle, world_vertices


@dataclass
class Config:
    manifest: Path | None = None
    output: Path = Path("run_out/physics")
    episode_id: str = "2026-02-20_17-04-41_blue_trash_can_drag_003"


mj = import_module("mujoco")


def main(config: Config):
    ep = load_form_hoi_episode(config.episode_id)
    out = config.output.resolve()
    xml = out / "mjcf/scene.xml"
    recording = out / "replay.rrd"
    manifest = load_json_record(CompiledSceneManifest, config.manifest) if config.manifest else None
    centers, q, lengths, radii = capsules(episode_small_layer(ep.episode_id, "soma"), ep)
    mesh = trimesh.load_scene(ep.object_mesh_path).to_geometry()
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("expected mesh")
    parts = bin_parts(mesh)
    initial = ep.room_frame.to_room_pose(ep.object_poses_world[0])
    upright = initial.copy()
    x, y = initial[:2, 0] / np.linalg.norm(initial[:2, 0])
    upright[:3, :3] = [[x, y, 0], [y, -x, 0], [0, 0, -1]]
    root = compile_scene(xml, mesh, parts, upright, lengths, radii, manifest, config.manifest.parent if config.manifest else None)
    m = mj.MjModel.from_xml_path(str(xml))
    d = mj.MjData(m)
    initial_qpos = d.qpos.copy()
    before, qp_after, _ = repair(m, d)
    displacement = repair_notes(m, initial_qpos, d.qpos)
    if before:
        displacement += f"\nPairs > 1 mm before QP: {before}, after QP: {qp_after}."
    else:
        displacement = "Pre-repair capture-fit overlaps: not measured (authored specs arrived collision-free with 0 pairs > 1 mm before QP; settling measured after authored/repaired placement)."
    if config.manifest and manifest:
        inventory = config.manifest.parent.parent / "room_evidence/inventory.json"
        if inventory.exists():
            evidence = {o.object_id: np.array(o.center_m) for o in load_json_record(RoomInventory, inventory).objects}
            # Compare bounds centers in room coordinates. Many body origins sit on the floor.
            compiled = mj.MjData(m)
            mj.mj_forward(m, compiled)
            offsets = []
            for obj in manifest.instances:
                if not obj.movable:
                    continue
                name = obj.object_id
                if name not in evidence:
                    offsets.append(f"{name}=unmatched")
                    continue
                geoms = np.flatnonzero(m.body_rootid[m.geom_bodyid] == m.body(name).id)
                vertices = np.vstack([world_vertices(m, compiled, g) for g in geoms])
                center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
                offsets.append(f"{name}={1000 * np.linalg.norm(evidence[name] - center):.2f}")
            displacement += "\nInventory to compiled collider bounds center offsets (mm, not QP movement): " + ", ".join(offsets)
    # Let the two leaning panels find their wall support before verification.
    rest = mj.MjData(m)
    rest.qpos[:] = d.qpos
    mj.mj_step(m, rest, nstep=1000)
    for j in np.flatnonzero(m.jnt_type == 0):
        a = m.jnt_qposadr[j]
        if m.body(m.jnt_bodyid[j]).name.startswith("white_board_"):
            d.qpos[a : a + 7] = rest.qpos[a : a + 7]
        body = root.find(f".//body[@name='{m.body(m.jnt_bodyid[j]).name}']")
        if body is None:
            raise ValueError(j)
        body.attrib.update(pos=vec(d.qpos[a : a + 3]), quat=vec(d.qpos[a + 3 : a + 7]))
    ET.ElementTree(root).write(xml)
    m = mj.MjModel.from_xml_path(str(xml))
    for values in (m.body_mass[1:], m.body_inertia[1:]):
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError(values)
    free = mj.MjData(m)
    free.joint("drag").qpos[3:] = rotmat_to_quat_wxyz(initial[:3, :3])
    free.joint("drag").qpos[2] = -min((s.vertices @ initial[2, :3]).min() for s in parts)
    if free.qpos.dtype != np.float64:
        raise ValueError("requires double precision")
    tracked = mj.MjData(m)
    mj.mj_forward(m, tracked)
    residual = max([0.0] + [-1000 * c.dist for c in tracked.contact])
    unstable, sweeps, drift = settle(m, mj.MjData(m))
    print(drift, flush=True)
    m.opt.timestep = 1 / 480
    rr.init("simtwin_physics", strict=True)
    temp = out / "raw.rrd"
    rr.save(temp)
    rr.log("physics", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for i, s in enumerate(parts):
        rr.log(
            f"physics/bin_colliders/{i}", rr.Mesh3D(vertex_positions=s.vertices, triangle_indices=s.faces, albedo_factor=[45, 110, 240]), static=True
        )
    rr.log("physics/bin_free/pose", rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=[245, 140, 25]), static=True)
    rr.log(
        "physics/bin_assisted/pose",
        rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=[0, 205, 140, 155]),
        static=True,
    )
    rr.log(
        "physics/bin_welded/pose",
        rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=[255, 45, 180, 175]),
        static=True,
    )
    rr.log(
        "physics/bin_tracked/pose",
        rr.Mesh3D(vertex_positions=mesh.vertices, triangle_indices=mesh.faces, albedo_factor=[40, 100, 230, 120]),
        static=True,
    )
    assisted = mj.MjData(m)
    assisted.qpos[:] = free.qpos
    grip = RimGrip(m, float(mesh.bounds[0, 2]))
    active_frames = 0
    assisted_errors = []
    assisted_angles = []
    assisted_tipped = False
    welded = mj.MjData(m)
    welded.qpos[:] = free.qpos
    weld = RimGrip(m, float(mesh.bounds[0, 2]), welded_grip=True)
    weld_active_frames = 0
    welded_errors = []
    welded_angles = []
    welded_tilts = []
    welded_yaws = []
    welded_times = []
    welded_floor_frames = 0
    welded_tipped = False
    floor_geom_id = m.geom("floor").id
    errors = []
    angles = []
    depths = []
    tipped = False
    frames = 0
    bin_id = m.body("bin").id
    for i, t in enumerate(ep.times_ns):
        rr.set_time("video_time", duration=np.timedelta64(t, "ns"))
        rr.set_time("frame_index", sequence=int(i))
        active = False
        weld_active = False
        valid = ep.pose_valid[i]
        tracked.mocap_pos[:] = centers[i]
        tracked.mocap_quat[:] = q[i]
        if valid:
            pose = ep.room_frame.to_room_pose(ep.object_poses_world[i])
            tracked.joint("drag").qpos[:] = [*pose[:3, 3], *rotmat_to_quat_wxyz(pose[:3, :3])]
        held_hand = weld.tracked_hold_hand(m, tracked) if valid else None
        if i:
            for k in range(1, 17):
                w = k / 16
                free.mocap_pos[:] = (1 - w) * centers[i - 1] + w * centers[i]
                rot = (1 - w) * q[i - 1] + w * q[i]
                free.mocap_quat[:] = rot / np.linalg.norm(rot, axis=1, keepdims=True)
                mj.mj_step(m, free)
                assisted.mocap_pos[:] = free.mocap_pos
                assisted.mocap_quat[:] = free.mocap_quat
                active |= grip.apply(m, assisted)
                mj.mj_step(m, assisted)
                welded.mocap_pos[:] = free.mocap_pos
                welded.mocap_quat[:] = free.mocap_quat
                weld_active |= weld.apply(m, welded, held_hand=held_hand, use_tracked_gate=True)
                mj.mj_step(m, welded)
        else:
            free.mocap_pos[:] = centers[i]
            free.mocap_quat[:] = q[i]
            assisted.mocap_pos[:] = centers[i]
            assisted.mocap_quat[:] = q[i]
            welded.mocap_pos[:] = centers[i]
            welded.mocap_quat[:] = q[i]
        active_frames += int(active)
        weld_active_frames += int(weld_active)
        rr.log(
            "physics/person_colliders/body",
            rr.Capsules3D(
                lengths=lengths,
                radii=radii,
                translations=centers[i] - Rotation.from_quat(q[i], scalar_first=True).as_matrix()[:, :, 2] * lengths[:, None] / 2,
                quaternions=q[i][:, [1, 2, 3, 0]],
            ),
        )
        for label, state in [("welded", welded), ("assisted", assisted), ("free", free), ("kinematic", tracked)]:
            if state is tracked and not valid:
                continue
            mj.mj_forward(m, state)
            x = state.joint("drag").qpos
            transform = rr.Transform3D(translation=x[:3], quaternion=x[[4, 5, 6, 3]])
            if state is tracked:
                rr.log("physics/bin_colliders", transform)
            rr.log("physics/bin_tracked/pose" if state is tracked else f"physics/bin_{label}/pose", transform)
            name, height, color = {
                "kinematic": ("Tracked", 0.42, [70, 160, 255]),
                "free": ("Free (contact)", 0.12, [245, 140, 25]),
                "assisted": ("Soft pull", 0.22, [0, 205, 140]),
                "welded": ("Welded grip", 0.32, [255, 45, 180]),
            }[label]
            rr.log("physics/labels/" + label, rr.Points3D([x[:3] + [0, 0, height]], labels=[name], show_labels=True, colors=[color], radii=0.015))
            contacts = [c for c in state.contact if bin_id in m.geom_bodyid[c.geom]]
            person_hits = [c for c in contacts if any(m.body_mocapid[m.geom_bodyid[c.geom]] >= 0)]
            if person_hits and state is tracked:
                frames += 1
                depths.extend(max(0.0, -c.dist * 1000) for c in person_hits)
            points = np.array([c.pos for c in contacts]).reshape(-1, 3)
            normals = np.array([c.frame[:3] for c in contacts]).reshape(-1, 3)
            rr.log(
                "physics/contacts/" + label,
                rr.Points3D(points, radii=0.008),
                rr.Arrows3D(origins=points, vectors=0.06 * normals),
                rr.AnyValues(depth_m=[-c.dist for c in contacts]),
            )
        if assisted.warning.number.any() or not np.isfinite(assisted.qpos).all():
            raise ValueError(i)
        assisted_tipped |= bool(-assisted.xmat[bin_id, 8] < np.sqrt(0.5))
        if valid:
            x = assisted.joint("drag").qpos
            y = tracked.joint("drag").qpos
            assisted_errors.append(float(np.linalg.norm(x[:3] - y[:3])))
            assisted_angles.append(float(np.degrees(2 * np.arccos(np.clip(abs(x[3:] @ y[3:]), 0, 1)))))
            rr.log("physics/metrics/assisted_pos_err_m", rr.Scalars(assisted_errors[-1]))
            rr.log("physics/metrics/assisted_rot_err_deg", rr.Scalars(assisted_angles[-1]))
        if welded.warning.number.any() or not np.isfinite(welded.qpos).all():
            raise ValueError(i)
        welded_tipped |= bool(-welded.xmat[bin_id, 8] < np.sqrt(0.5))
        welded_floor_frames += int(
            any(bin_id in m.geom_bodyid[c.geom] and floor_geom_id in c.geom for c in welded.contact)
        )
        if valid:
            x = welded.joint("drag").qpos
            y = tracked.joint("drag").qpos
            welded_errors.append(float(np.linalg.norm(x[:3] - y[:3])))
            welded_angles.append(float(np.degrees(2 * np.arccos(np.clip(abs(x[3:] @ y[3:]), 0, 1)))))
            rw = welded.xmat[bin_id].reshape(3, 3)
            rt = tracked.xmat[bin_id].reshape(3, 3)
            welded_tilts.append(float(np.degrees(np.arccos(np.clip(-rw[2, 2], -1.0, 1.0)))))
            dy = np.arctan2(rw[1, 0], rw[0, 0]) - np.arctan2(rt[1, 0], rt[0, 0])
            welded_yaws.append(abs(float(np.degrees(np.arctan2(np.sin(dy), np.cos(dy))))))
            welded_times.append(float(t) / 1e9)
            rr.log("physics/metrics/welded_pos_err_m", rr.Scalars(welded_errors[-1]))
            rr.log("physics/metrics/welded_rot_err_deg", rr.Scalars(welded_angles[-1]))
        if free.warning.number.any() or not np.isfinite(free.qpos).all():
            raise ValueError(i)
        tipped |= bool(-free.xmat[bin_id, 8] < np.sqrt(0.5))
        if valid:
            x = free.joint("drag").qpos
            y = tracked.joint("drag").qpos
            errors.append(float(np.linalg.norm(x[:3] - y[:3])))
            angles.append(float(np.degrees(2 * np.arccos(np.clip(abs(x[3:] @ y[3:]), 0, 1)))))
            rr.log("physics/metrics/free_pos_err_m", rr.Scalars(errors[-1]))
            rr.log("physics/metrics/free_rot_err_deg", rr.Scalars(angles[-1]))
    rr.disconnect()
    subprocess.run(["rerun", "rrd", "optimize", "--output", str(recording), str(temp)], check=True)
    temp.unlink()
    w_max_pos_i = int(np.argmax(welded_errors))
    w_max_tilt_i = int(np.argmax(welded_tilts))
    w_max_yaw_i = int(np.argmax(welded_yaws))
    replay = BinReplayReport(
        ep.frame_count,
        len(errors),
        float(m.body_mass[bin_id]),
        0.45,
        len(parts),
        True,
        frames,
        float(np.mean(depths)) if depths else 0.0,
        float(np.median(errors)),
        float(np.mean(errors)),
        errors[-1],
        float(np.median(errors[:60])),
        float(np.median(angles)),
        angles[-1],
        tipped,
        f"First 2 s mean {np.mean(errors[:60]):.6f} m. Fitted open shell. HDPE 950 kg/m³ × ~1 m² × 1.47 mm. Assumed carpet friction 0.45. The hand capsules can push or tip the bin but cannot maintain a grasp in free mode.\n"
        f"Grasp-assisted (contact-gated, 5 cm rim proximity): active_frames={active_frames}, median_pos_err_m={np.median(assisted_errors)}, max_pos_err_m={max(assisted_errors)}, final_pos_err_m={assisted_errors[-1]}, median_rot_err_deg={np.median(assisted_angles)}, tipped={assisted_tipped}, final_rot_err_deg={assisted_angles[-1]}\n"
        f"Welded grip (tracked-contact-assisted, 2.5 cm tracked gate / 25 cm init, 90 N pull + 18 N*m upright stabilizer, floor collisions enabled): active_frames={weld_active_frames}, floor_contact_frames={welded_floor_frames}, median_pos_err_m={np.median(welded_errors)}, max_pos_err_m={welded_errors[w_max_pos_i]}, max_pos_err_s={welded_times[w_max_pos_i]:.2f}, final_pos_err_m={welded_errors[-1]}, median_rot_err_deg={np.median(welded_angles)}, final_rot_err_deg={welded_angles[-1]}, median_tilt_deg={np.median(welded_tilts):.2f}, max_tilt_deg={welded_tilts[w_max_tilt_i]:.2f}, max_tilt_s={welded_times[w_max_tilt_i]:.2f}, final_tilt_deg={welded_tilts[-1]:.2f}, median_yaw_err_deg={np.median(welded_yaws):.2f}, max_yaw_err_deg={welded_yaws[w_max_yaw_i]:.2f}, max_yaw_err_s={welded_times[w_max_yaw_i]:.2f}, final_yaw_err_deg={welded_yaws[-1]:.2f}, tipped={welded_tipped}",
    )
    count = int(sum(m.jnt_type == 0))
    save_json_record(
        PhysicsReport(
            ep.episode_id,
            str(xml),
            str(recording),
            True,
            9 if manifest is None else len(manifest.instances) + 1,
            count,
            True,
            before,
            qp_after,
            float(residual),
            10.0,
            count - len(unstable),
            tuple(unstable),
            sweeps,
            replay,
            displacement + "\n" + drift,
        ),
        out / "physics_report.json",
    )
