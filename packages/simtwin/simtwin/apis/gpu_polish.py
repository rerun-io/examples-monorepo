"""Budgeted standalone Cycles render and room evaluation."""

import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import rerun as rr
import trimesh
from PIL import Image

from simtwin.adapter_form_hoi import load_form_hoi_episode
from simtwin.paths import DEFAULT_BLENDER_BIN, MAIN_EPISODE, episode_work_dir
from simtwin.scene_compile import Job, View, evaluate
from simtwin.types import CompiledSceneManifest, load_json_record, save_json_record


@dataclass(frozen=True, slots=True)
class Config:
    work: Path = episode_work_dir(MAIN_EPISODE)
    out: Path = Path("run_out/gpu_polish")
    device: Literal["gpu", "cpu"] = "gpu"
    samples: int = 128
    scale: float = 1.0
    max_seconds: int = 840

    def __post_init__(self) -> None:
        if not 0 < self.max_seconds <= 840 or self.samples < 1 or not 0.05 <= self.scale <= 1:
            raise ValueError("Expected 1–840 seconds, positive samples and scale 0.05–1")


def main(config: Config) -> None:
    # Cover Python preparation and scoring as well as the active Blender process.
    active: subprocess.Popen | None = None

    def expire() -> None:
        if active is not None:
            active.kill()
        os._exit(124)

    guard = threading.Timer(config.max_seconds, expire)
    guard.daemon = True
    guard.start()
    try:
        out = config.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out) as folder:
            tmp = Path(folder)

            def render(stage: str) -> None:
                nonlocal active
                env = os.environ.copy()
                if config.device == "cpu":
                    env["CUDA_VISIBLE_DEVICES"] = ""
                cmd = [
                    str(DEFAULT_BLENDER_BIN),
                    "-b",
                    "--factory-startup",
                    "-t",
                    "2",
                    "--python-exit-code",
                    "1",
                    "-P",
                    str(Path(__file__).resolve().parents[1] / "_blender_gpu_hero.py"),
                    "--",
                    str(tmp),
                    stage,
                    config.device,
                    str(config.samples),
                    str(config.scale),
                ]
                with subprocess.Popen(cmd, env=env) as active:
                    if config.device == "gpu":
                        try:
                            while active.poll() is None:
                                usage = subprocess.check_output(
                                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True, timeout=4
                                )
                                for line in usage.splitlines():
                                    pid, mib = line.split(",")
                                    if int(pid) == active.pid and int(mib) >= 22000:
                                        raise MemoryError("Stopped Blender before the 24 GB limit")
                                time.sleep(0.25)
                        finally:
                            if active.poll() is None:
                                active.kill()
                    if active.wait():
                        raise subprocess.CalledProcessError(active.returncode, cmd)

            room = config.work.resolve() / "room_objects"
            manifest = load_json_record(CompiledSceneManifest, room / "compiled_manifest.json")
            episode = load_form_hoi_episode(manifest.episode_id)
            views = []
            for cam in episode.cameras:
                k = cam.K
                views.append(
                    View(
                        cam.name,
                        (episode.room_frame.room_T_world @ cam.world_T_cam).tolist(),
                        (
                            float(k[0, 0] * 768 / cam.width),
                            float(k[1, 1] * 576 / cam.height),
                            float(k[0, 2] * 768 / cam.width),
                            float(k[1, 2] * 576 / cam.height),
                        ),
                    )
                )
            objects = tuple(replace(o, visual_mesh_path=str(room / o.visual_mesh_path)) for o in manifest.instances)
            save_json_record(replace(manifest, instances=objects), tmp / "room.json")
            save_json_record(Job((), tuple(views), {}), tmp / "views.json")
            render("capture")
            paths = {}
            for view in views:
                name = view.name + ".png"
                paths[view.name] = str(tmp / name)
                with Image.open(out / name) as image:
                    image.resize((768, 576)).save(tmp / name)
            evidence = config.work / "room_evidence"
            cloud = trimesh.load(evidence / "room_cloud.ply")
            if not isinstance(cloud, trimesh.points.PointCloud):
                raise ValueError("Expected room cloud")
            cv2.setNumThreads(2)
            vertices = np.fromfile(tmp / "vertices", dtype=np.float32).reshape(-1, 3)
            evaluate(replace(manifest, render_paths=paths), views, np.asarray(cloud.vertices), vertices, evidence, out, tmp)
            render("overview")
            person = config.work / "person"
            mesh = trimesh.load_mesh(person / "clothed_template.glb", process=False)
            if not isinstance(mesh.visual, trimesh.visual.TextureVisuals):
                raise ValueError("Missing garment UVs")
            with Image.open(person / "clothed_texture.png") as texture:
                mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, image=texture.copy())
            for sec in (7, 16):
                frame = int(np.argmin(abs(episode.times_ns - sec * 10**9)))
                if not episode.pose_valid[frame]:
                    raise ValueError(f"Invalid bin pose at {sec}s")
                for chunk in rr.chunk.RrdReader(person / "person_track.rrd").stream():
                    if chunk.is_static or not str(chunk.entity_path).endswith("/clothed/mesh"):
                        continue
                    batch = chunk.to_record_batch()
                    rows = np.flatnonzero(batch.column("frame_index").to_numpy() == frame)
                    if rows.size:
                        points = batch.column("Mesh3D:vertex_positions")[int(rows[0])].values.flatten().to_numpy().reshape(-1, 3)
                        if points.shape != mesh.vertices.shape:
                            raise ValueError("Template and track disagree")
                        mesh.vertices = points
                        mesh.export(tmp / "person.glb")
                        break
                else:
                    raise ValueError(f"Missing clothed frame {frame}")
                asset = trimesh.load_scene(episode.object_mesh_path)
                asset.apply_transform(episode.room_frame.room_T_world @ episode.object_poses_world[frame])
                asset.export(tmp / "bin.glb")
                render(f"hero_{sec}s")
    finally:
        guard.cancel()
