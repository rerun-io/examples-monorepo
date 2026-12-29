"""FORM-HOI bin and SOMA capsule geometry."""

from pathlib import Path
from xml.etree import ElementTree as ET

import coacd
import numpy as np
import rerun as rr
import trimesh
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from simtwin.coords import rotmat_to_quat_wxyz


def hollow(parts):
    # Upper cavity and access from the rim, in the GLB's negative-Z up frame.
    for part in parts:
        planes = ConvexHull(part.vertices).equations
        if any(np.all(planes[:, 2] * z + planes[:, 3] <= 1e-7) for z in np.linspace(-0.29, -0.1, 25)):
            return False
    return True


def bin_parts(mesh):
    """Fit an open tapered shell to the scan. Its reconstructed interior has a false cap."""
    coacd.set_log_level("error")
    bottom, top = mesh.bounds[1, 2], mesh.bounds[0, 2]
    # Rounded rectangular cross section. Use thicker collision walls for reliable contacts.
    ring = np.array([[1, 0.82], [0.82, 1], [-0.82, 1], [-1, 0.82], [-1, -0.82], [-0.82, -1], [0.82, -1], [1, -0.82]])
    radius = min(mesh.extents[:2]) / 2
    vertices = np.vstack(
        [
            np.column_stack((ring * r, np.full(8, z)))
            for r, z in [(radius * 0.84, bottom), (radius, top), (radius - 0.009, top), (radius * 0.84 - 0.009, bottom - 0.009)]
        ]
    )
    faces = []
    for k in range(3):
        for i in range(8):
            a, b = k * 8 + i, k * 8 + (i + 1) % 8
            faces.extend([[a, b, b + 8], [a, b + 8, a + 8]])
    for i in range(1, 7):
        faces.extend([[0, i + 1, i], [24, 24 + i, 25 + i]])
    shell = trimesh.Trimesh(vertices, faces)
    shell.fix_normals()
    raw = coacd.run_coacd(
        coacd.Mesh(shell.vertices, shell.faces), threshold=0.025, max_convex_hull=28, preprocess_mode="off", mcts_iterations=30, mcts_max_depth=2
    )
    parts = [trimesh.convex.convex_hull(v) for v, _ in raw]
    if len(parts) < 6 or not hollow(parts):
        raise ValueError("blocked cavity")
    return parts


def capsules(path, episode):
    frames = {}
    names = []
    for chunk in rr.chunk.RrdReader(path).stream():
        batch = chunk.to_record_batch()
        if "joint_names" in batch.schema.names:
            names = batch["joint_names"][0].as_py()
        if "Points3D:positions" in batch.schema.names:
            for t, p in zip(batch["frame_index"], batch["Points3D:positions"], strict=True):
                frames[t.as_py()] = episode.room_frame.to_room_points(np.array(p.as_py()))
    joints = np.stack([frames[i] for i in range(episode.frame_count)])
    links = [
        ("LeftLeg", "RightLeg", 0.105),
        ("Hips", "Spine2", 0.115),
        ("Spine2", "Chest", 0.14),
        ("LeftArm", "RightArm", 0.08),
        ("Neck1", "Head", 0.065),
        ("Head", "HeadEnd", 0.085),
    ]
    for side in ("Left", "Right"):
        links.extend(
            (side + a, side + b, r)
            for a, b, r in [
                ("Arm", "ForeArm", 0.047),
                ("ForeArm", "Hand", 0.038),
                ("Hand", "HandMiddle3", 0.039),
                ("Leg", "Shin", 0.073),
                ("Shin", "Foot", 0.05),
                ("Foot", "ToeBase", 0.045),
            ]
        )
    endpoints = joints[:, [[names.index(a), names.index(b)] for a, b, _ in links]]
    centers = endpoints.mean(axis=2)
    axes = endpoints[:, :, 1] - endpoints[:, :, 0]
    lengths = np.linalg.norm(axes, axis=2)
    axes /= lengths[:, :, None]
    # Shortest rotation from local +Z. Keep quaternion signs continuous for nlerp.
    quats = np.concatenate([(1 + axes[:, :, 2:]), np.cross([0, 0, 1], axes)], axis=2)
    quats /= np.linalg.norm(quats, axis=2, keepdims=True)
    for i in range(1, len(quats)):
        quats[i, (quats[i] * quats[i - 1]).sum(axis=1) < 0] *= -1
    return centers, quats, np.median(lengths, axis=0), [r for _, _, r in links]


def vec(x):
    return " ".join(map(str, x))


def compile_scene(path: Path, mesh, parts, pose, lengths, radii, manifest, manifest_dir: Path | None = None):
    assets = path.parent / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    root = ET.Element("mujoco")
    add = ET.SubElement
    add(root, "compiler", angle="radian")
    add(root, "option", timestep=".002", gravity="0 0 -9.81")
    add(add(root, "default"), "geom", friction=".45 .005 .001", solref=".006 1", condim="6")
    asset = add(root, "asset")
    world = add(root, "worldbody")
    add(world, "geom", type="plane", size="6 6 .1", name="floor")

    def export(body, name, shape, mass, **attrs):
        target = assets / (name + ".stl")
        shape.export(target)
        if mass and not trimesh.load_mesh(target).is_volume:
            raise ValueError(name)
        add(asset, "mesh", name=name, file="assets/" + target.name)
        add(body, "geom", mesh=name, type="mesh", mass=str(mass), **attrs)

    if manifest is None:
        for sign in (-1, 1):
            for x in (-3, -1, 1, 3):
                add(world, "geom", type="box", pos=vec([x, 4 * sign, 0.45]), size=".5 .35 .45")
            for axis in (0, 1):
                pos = [0, 0, 1.5]
                size = [5, 5, 1.5]
                pos[axis] = 5 * sign
                size[axis] = 0.05
                add(world, "geom", type="box", pos=vec(pos), size=vec(size))
    else:
        for index, obj in enumerate(manifest.instances):
            body = add(world, "body", name=obj.object_id, pos=vec(obj.pose_pos_m), quat=vec(obj.pose_quat_wxyz))
            if obj.movable:
                add(body, "freejoint")
            bodies = {"root": body}
            if obj.joints:
                bodies[obj.joints[0].parent_part] = body
            for j in obj.joints:
                if j.kind not in ("hinge", "slide"):
                    continue
                child = add(bodies[j.parent_part], "body", name=obj.object_id + "/" + j.child_part)
                bodies[j.child_part] = child
                add(
                    child,
                    "joint",
                    name=obj.object_id + "/" + j.name,
                    type=j.kind,
                    pos=vec(j.anchor_m),
                    axis=vec(j.axis),
                    range=vec([j.range_min, j.range_max]),
                    ref=str(j.initial_value),
                    damping=str(j.damping),
                    frictionloss=str(j.frictionloss),
                )
            mat = obj.material
            resolved = [Path(p) if Path(p).is_absolute() or manifest_dir is None else manifest_dir / p for p in obj.collider_mesh_paths]
            shapes = [trimesh.load_mesh(p).convex_hull for p in resolved]
            volume = sum(s.volume for s in shapes)
            for i, (p, s) in enumerate(zip(obj.collider_mesh_paths, shapes, strict=True)):
                stem = Path(p).stem
                key = next((j.child_part for j in obj.joints if j.child_part in stem), "root")
                # Blender exports numbered convex parts in construction order.
                if "_part_" in stem:
                    part = int(stem.rsplit("_", 1)[1])
                    key = {4: "caster-1_-1", 8: "caster1_-1"}.get(part, "root") if obj.object_id == "whiteboard_01" else "root"
                    if obj.object_id == "door_01" and part == 5:
                        key = "door_panel"
                    if obj.object_id == "wet_floor_sign_01" and part == 1:
                        key = "rear"
                    if obj.object_id == "drawer_credenza_01" and part >= 9:
                        key = ("drawer_top", "drawer_mid", "drawer_bot")[part - 9]
                    if obj.object_id.startswith("office_chair_") and part >= 11:
                        key = "upper_seat"
                export(
                    bodies[key],
                    f"room_{index}_{i}",
                    s,
                    obj.mass_kg * s.volume / volume,
                    **({"contype": "0", "conaffinity": "0"} if obj.object_id == "room_floor" else {}),
                    friction=vec([mat.friction_sliding, mat.friction_torsional, mat.friction_rolling]),
                )
    pos = pose[:3, 3].copy()
    pos[2] = -min((s.vertices @ pose[2, :3]).min() for s in parts)
    body = add(world, "body", name="bin", pos=vec(pos), quat=vec(rotmat_to_quat_wxyz(pose[:3, :3])))
    add(body, "freejoint", name="drag")
    export(body, "bin_visual", mesh, 0, contype="0", conaffinity="0", rgba="0 .3 .85 1")
    volume = sum(s.volume for s in parts)
    for i, s in enumerate(parts):
        export(body, f"bin_hull_{i}", s, 1.4 * s.volume / volume, rgba="0 0 1 0")
    for i, (length, r) in enumerate(zip(lengths, radii, strict=True)):
        person = add(world, "body", name=f"person_{i}", mocap="true", pos="0 0 10")
        add(person, "geom", type="capsule", size=vec([r, length / 2]), contype="2", conaffinity="1")
    ET.indent(root)
    ET.ElementTree(root).write(path)
    return root


class RimGrip:
    """Attach one hand at a time to the upper 8 cm of the convex walls."""

    def __init__(self, model, rim_z: float, *, welded_grip: bool = False):
        self.welded_grip = welded_grip
        self.bin = model.body("bin").id
        self.walls = np.flatnonzero((model.geom_bodyid == self.bin) & (model.geom_contype != 0))
        self.hands = [model.body(f"person_{i}").id for i in (8, 14)]
        self.hand = None
        self.rim_z = rim_z

    def tracked_hold_hand(self, model, tracked_state, threshold_m: float = 0.025) -> int | None:
        """Return the mocap hand body currently holding the tracked bin's rim, or None."""
        from importlib import import_module

        mj = import_module("mujoco")
        mj.mj_fwdPosition(model, tracked_state)
        origin = tracked_state.xpos[self.bin]
        rotation = tracked_state.xmat[self.bin].reshape(3, 3)
        segment = np.zeros(6)
        best_hand: int | None = None
        best_dist: float = threshold_m
        for hand in self.hands:
            for wall in self.walls:
                dist = mj.mj_geomDistance(model, tracked_state, model.body_geomadr[hand], wall, threshold_m + 0.02, segment)
                if dist < best_dist and (segment[3:] - origin) @ rotation[:, 2] <= self.rim_z + 0.10:
                    best_dist = dist
                    best_hand = hand
        return best_hand

    def apply(self, model, state, *, held_hand: int | None = None, use_tracked_gate: bool = False) -> bool:
        from importlib import import_module

        mj = import_module("mujoco")
        force = state.xfrc_applied[self.bin]
        force[:] = 0
        mj.mj_fwdPosition(model, state)
        origin = state.xpos[self.bin]
        rotation = state.xmat[self.bin].reshape(3, 3)
        segment = np.zeros(6)
        if self.welded_grip and use_tracked_gate:
            if held_hand is None:
                self.hand = None
                return False
            center = state.xpos[held_hand]
            hand_rotation = state.xmat[held_hand].reshape(3, 3)
            if self.hand != held_hand:
                best_d: float = 0.25
                best_p: np.ndarray | None = None
                for wall in self.walls:
                    dist = mj.mj_geomDistance(model, state, model.body_geomadr[held_hand], wall, 0.26, segment)
                    if dist < best_d and (segment[3:] - origin) @ rotation[:, 2] <= self.rim_z + 0.12:
                        best_d = dist
                        best_p = segment[3:].copy()
                if best_p is None:
                    self.hand = None
                    return False
                self.hand = held_hand
                self.local = rotation.T @ (best_p - origin)
                self.offset = hand_rotation.T @ (best_p - center)
                self.previous = np.zeros(3)
            anchor = origin + rotation @ self.local
            error = center + hand_rotation @ self.offset - anchor
            pull = 2200 * error + 75 * (error - self.previous) / model.opt.timestep
            self.previous = error
            force[:3] = pull / max(1.0, np.linalg.norm(pull) / 90.0)
            # Capsule bones carry no physical wrist-roll measurement; apply bounded upright/damping rim couple (<= 18 N*m).
            up_err = np.cross(-rotation[:, 2], np.array([0.0, 0.0, 1.0]))
            torque = 45.0 * up_err - 4.0 * rotation @ state.joint("drag").qvel[3:]
            force[3:] = np.cross(anchor - state.xipos[self.bin], force[:3]) + torque / max(1.0, np.linalg.norm(torque) / 18.0)
            return True
        for hand in sorted(self.hands, key=lambda h: h != self.hand):
            center = state.xpos[hand]
            if np.linalg.norm(center - origin) > 1:
                continue
            for wall in self.walls:
                distance = mj.mj_geomDistance(model, state, model.body_geomadr[hand], wall, 0.051, segment)
                if distance > 0.05 or (segment[3:] - origin) @ rotation[:, 2] > self.rim_z + 0.08:
                    continue
                hand_rotation = state.xmat[hand].reshape(3, 3)
                if self.hand != hand:
                    self.hand = hand
                    self.local = rotation.T @ (segment[3:] - origin)
                    self.offset = hand_rotation.T @ (segment[3:] - center)
                    self.previous = np.zeros(3)
                    self.relative = hand_rotation.T @ rotation
                anchor = origin + rotation @ self.local
                error = center + hand_rotation @ self.offset - anchor
                if self.welded_grip:
                    pull = 2200 * error + 75 * (error - self.previous) / model.opt.timestep
                    self.previous = error
                    force[:3] = pull / max(1, np.linalg.norm(pull) / 90)
                    angle = Rotation.from_matrix(hand_rotation @ self.relative @ rotation.T).as_rotvec()
                    torque = 85 * angle - 5 * rotation @ state.joint("drag").qvel[3:]
                    # Limit the wrist couple separately from the moment of the rim force.
                    force[3:] = np.cross(anchor - state.xipos[self.bin], force[:3]) + torque / max(1, np.linalg.norm(torque) / 18)
                    return True
                pull = 450 * error + 22 * (error - self.previous) / model.opt.timestep
                self.previous = error
                force[:3] = pull / max(1, np.linalg.norm(pull) / 60)
                force[3:] = np.cross(anchor - state.xipos[self.bin], force[:3]) - 0.08 * rotation @ state.joint("drag").qvel[3:]
                return True
        self.hand = None
        return False
