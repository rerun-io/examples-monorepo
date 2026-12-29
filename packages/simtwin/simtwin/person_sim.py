"""Captured motion remains authoritative. Flex is a separate diagnostic."""

from dataclasses import dataclass

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from serde import serde


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ClothResult:
    seconds: float
    stable: bool
    max_displacement_m: float
    max_speed_m_s: float
    final_kinetic_j: float
    max_penetration_m: float


def cloth(out, joints):
    """A 30 by 40 cm front panel pinned along its upper edge, in torso coordinates."""
    width = 16
    height = 20
    with (out / "panel.obj").open("w") as file:
        for y in range(height):
            for x in range(width):
                print("v", (x - 7.5) * 0.02, -0.132, 0.19 - y * 0.02, file=file)
        for y in range(height - 1):
            for x in range(width - 1):
                i = y * width + x + 1
                print("f", i, i + width, i + 1, file=file)
                print("f", i + 1, i + width, i + width + 1, file=file)
    path = out / "flex_cloth_test.xml"
    pins = " ".join(map(str, range(width)))
    path.write_text(f"""<mujoco>
    <option timestep=".002" iterations="12" solver="CG"/>
    <worldbody><body name="torso" mocap="true">
    <geom type="capsule" size=".12 .18" friction=".6"/>
    <!-- Assumed 1 mm textile, 250 kg/m3, 0.12 m2 -->
    <flexcomp name="top" type="mesh" file="panel.obj" dim="2" radius=".002" mass=".03">
    <contact selfcollide="none" friction=".6"/>
    <edge equality="true" damping=".05"/>
    <pin id="{pins}"/></flexcomp>
    </body></worldbody></mujoco>""")
    model = mj.MjModel.from_xml_path(str(path))  # pyrefly: ignore[missing-attribute]
    data = mj.MjData(model)  # pyrefly: ignore[missing-attribute]
    poses = joints[:151].astype(float)
    z = poses[:, 3] - poses[:, 0]
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    y = np.cross(z, poses[:, 11] - poses[:, 3])
    y /= np.linalg.norm(y, axis=1, keepdims=True)
    rotations = Rotation.from_matrix(np.stack([np.cross(y, z), y, z], axis=2)).as_quat()[:, [3, 0, 1, 2]]
    centers = (poses[:, 3] + poses[:, 0]) / 2
    disp = speed = penetration = energy = 0.0
    stable = True
    previous = None
    initial = data.flexvert_xpos.copy()
    for step in range(2500):
        t = step * 0.002 * 30
        i = int(t)
        j = min(i + 1, len(poses) - 1)
        a = t - i
        data.mocap_pos[0] = (1 - a) * centers[i] + a * centers[j]
        q, r = rotations[i], rotations[j]
        quat = (1 - a) * q + a * (r if q @ r >= 0 else -r)
        data.mocap_quat[0] = quat / np.linalg.norm(quat)
        mj.mj_step(model, data)  # pyrefly: ignore[missing-attribute]
        pts = data.flexvert_xpos.copy()
        if not np.isfinite(pts).all() or data.warning.number.any():
            stable = False
            break
        if previous is None:
            initial = pts
        else:
            velocities = np.linalg.norm(pts - previous, axis=1) / 0.002
            speed = max(speed, float(velocities.max()))
            energy = float(0.015 * np.mean(velocities**2))
            disp = max(disp, float(np.linalg.norm(pts - initial, axis=1).max()))
        previous = pts
        local = (pts - data.mocap_pos[0]) @ data.xmat[1].reshape(3, 3)
        local[:, 2] -= local[:, 2].clip(-0.18, 0.18)
        penetration = max(penetration, float(0.122 - np.linalg.norm(local, axis=1).min()))
    return ClothResult(float(data.time), stable and speed < 50 and disp < 10, disp, speed, energy, penetration)


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Poke:
    maximum: int
    mean: float


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class PersonR2SimReport:
    cloth: ClothResult
    frames: list[int]
    poke: dict[str, Poke]
    replay: str = "captured"
    coverage: str = "Reference body vertices within 6 cm of each garment. Outward projection beyond closest triangle exceeds 1.5 mm."


def audit(tracks, frames):
    import trimesh
    from scipy.spatial import cKDTree  # pyrefly: ignore[missing-module-attribute]

    from simtwin.person import normals

    body, faces, _ = tracks["body_collision"]
    results = {}
    for name in ("hair", "top", "trousers", "shoes"):
        if name not in tracks:
            continue
        v, f, _ = tracks[name]
        # Limit the exact triangle search to nearby reference vertices.
        candidates = cKDTree(v[0]).query(body[0])[0] < 0.06 + np.linalg.norm(v[0, f] - v[0, f[:, 0, None]], axis=2).max()
        covered = np.where(candidates)[0]
        counts = []
        for t in frames:
            mesh = trimesh.Trimesh(v[t], f, process=False)
            points = body[t, covered]
            if not len(points):
                counts.append(0)
                continue
            nearest, d, _ = trimesh.proximity.closest_point(mesh, points)
            signed = ((points - nearest) * normals(body[t], faces)[covered]).sum(1)
            if t == 0:
                covered = covered[d < 0.06]
                signed = signed[d < 0.06]
            counts.append(int((signed > 0.0015).sum()))
        results[name] = Poke(max(counts), float(np.mean(counts)))
    return results


def export_groups(out, manifest, tracks):
    import xml.etree.ElementTree as et

    import trimesh

    root = et.Element("mujoco")
    assets = et.SubElement(root, "asset")
    world = et.SubElement(root, "worldbody")
    for spec in manifest.parts:
        name = spec.part_name
        if name == "body_skin":
            continue
        group = ("body_collision", "hair", "top", "trousers", "shoes", "glasses").index(name)
        key = "garment_" + name if name in ("top", "trousers") else name
        v, f, _ = tracks[name]
        mesh = trimesh.Trimesh(v[0], f, process=False)
        mesh.export(out / f"{key}.obj")
        et.SubElement(assets, "mesh", name=key, file=f"{key}.obj")
        node = et.SubElement(world, "body", name=key)
        node.append(
            et.Comment(
                f" Assumed thickness {spec.material_thickness_mm} mm, density {spec.material_density_kg_m3} kg/m3, sliding friction {spec.material_friction} "
            )
        )
        contact = str(int(group == 0))
        et.SubElement(
            node,
            "geom",
            type="mesh",
            mesh=key,
            name=key,
            group=str(group),
            density=str(spec.material_density_kg_m3),
            friction=str(spec.material_friction),
            contype=contact,
            conaffinity=contact,
        )
    et.indent(root)
    path = out / "person_parts.xml"
    et.ElementTree(root).write(path)
    mj.MjModel.from_xml_path(str(path))  # pyrefly: ignore[missing-attribute]


def recording(out, ep, tracks, manifest):
    import subprocess

    import rerun as rr
    import rerun.blueprint as bp
    from PIL import Image

    from simtwin.paths import recording_id_for_episode

    root = "/world/simtwin/person_r2"
    blueprint = bp.Blueprint(
        bp.Spatial3DView(origin="/world", contents=[root + "/**"], overrides={root + "/body_collision": bp.EntityBehavior(visible=False)})
    )
    blueprint.save("dataforge", out / "person_r2.rbl")
    rec = rr.RecordingStream("dataforge", recording_id=recording_id_for_episode("form-hoi", manifest.episode_id))
    raw = out / "raw.rrd"
    rec.save(raw, default_blueprint=blueprint)
    rec.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    for spec in manifest.parts:
        name = spec.part_name
        v, f, uv = tracks[name]
        entity = f"{root}/{name}"
        if name == "body_collision":
            ids = np.arange(v.shape[1])
            mesh = rr.Mesh3D.from_fields(triangle_indices=f, albedo_factor=[140, 140, 140, 255])
        else:
            with Image.open(spec.texture_path) as image:
                tex = image.convert("RGB")
            _, ids, index = np.unique(np.column_stack((f.ravel(), uv.reshape(-1, 2))), axis=0, return_index=True, return_inverse=True)
            mesh = rr.Mesh3D.from_fields(
                triangle_indices=index.reshape(-1, 3),
                vertex_texcoords=uv.reshape(-1, 2)[ids],
                albedo_texture_buffer=tex.tobytes(),
                albedo_texture_format=rr.encodings.ImageFormat(width=tex.width, height=tex.height, color_model="RGB", channel_datatype="U8"),
            )
            ids = f.ravel()[ids]
        rec.log(entity, mesh, static=True)
        for start in range(0, len(v), 32):
            sl = slice(start, min(len(v), start + 32))
            pts = v[sl][:, ids]
            rec.send_columns(
                entity,
                indexes=[
                    rr.TimeColumn("frame_index", sequence=ep.frame_indices[sl]),
                    rr.TimeColumn("video_time", duration=ep.times_ns[sl].astype("timedelta64[ns]")),
                ],
                columns=rr.Mesh3D.columns(vertex_positions=pts.reshape(-1, 3)).partition([len(ids)] * len(pts)),
            )
    rec.flush()
    rec.disconnect()
    subprocess.run(["rerun", "rrd", "optimize", "--output", out / "person_r2.rrd", raw], check=True)
    raw.unlink()
