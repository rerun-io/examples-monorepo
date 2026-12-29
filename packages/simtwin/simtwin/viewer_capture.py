import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from simtwin.blueprint import physics_layout


def clip(out: Path, frames: int = 300) -> None:
    with TemporaryDirectory(dir=out) as tmp:
        subprocess.run(["rerun", "rrd", "split", "--timeline", "frame_index", "-t", str(frames), "-o", tmp, out / "merged.rrd"], check=True)
        subprocess.run(["rerun", "rrd", "optimize", "--output", out / "web.rrd", Path(tmp) / f"merged_0__{frames}.rrd"], check=True)
    if (out / "web.rrd").stat().st_size >= 160_000_000:
        raise ValueError("Web recording exceeds 160 MB. Reduce clip_frames.")


def capture(out: Path, video: bool) -> None:
    agents_scripts = Path.home() / ".agents/skills/rerun-viewer-validation/scripts"
    scripts = agents_scripts if agents_scripts.is_dir() else Path.home() / ".codex/skills/rerun-viewer-validation/scripts"
    driver = "/usr/share/vulkan/icd.d/lvp_icd.json"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        VK_ICD_FILENAMES=driver,
        VK_DRIVER_FILES=driver,
        WGPU_BACKEND="vulkan",
        LIBGL_ALWAYS_SOFTWARE="1",
        OMP_NUM_THREADS="2",
        LP_NUM_THREADS="2",
    )
    args = ["--rbl", out / "blueprint.rbl", "--timeline", "video_time"]
    subprocess.run(
        [
            sys.executable,
            scripts / "stills.py",
            "--rrd",
            out / "merged.rrd",
            *args,
            "--at",
            "2s",
            "--at",
            "7s",
            "--at",
            "16s",
            "--out-dir",
            out / "shots",
        ],
        env=env,
        check=True,
    )
    physics = out / "physics.rbl"
    physics_layout().save("dataforge", physics)
    subprocess.run(
        [
            sys.executable,
            scripts / "stills.py",
            "--rrd",
            out / "merged.rrd",
            "--rbl",
            physics,
            "--timeline",
            "video_time",
            "--at",
            "10s",
            "--out-dir",
            out / "shots",
            "--name",
            "physics",
        ],
        env=env,
        check=True,
    )
    (out / "shots/physics-video_time@10000000000.png").replace(out / "shots/shot-physics@10s.png")
    if video:
        subprocess.run(
            [sys.executable, scripts / "rrd_to_video.py", "--rrd", out / "web.rrd", *args, "--fps", "8", "--embed", out / "review"],
            env=env,
            check=True,
        )
