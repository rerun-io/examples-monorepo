"""One ARKitScenes segment, read from the Rerun catalog, as a slam-rs mono clip for `replay_native` and the iPad.

The VIO inputs come from the replay's own catalog reader (`slam_rs::catalog`, through `slam-rs clip`), with the
iPad's options: the wide camera `cam_00`, area-downscaled 3x, and mono-init-r2's phone IMU noise x0.5 for a segment
that states none (ARKitScenes). The rig, intrinsics (per-frame median), `T_imu_cam` and clocks are the segment's.

Output files (the format of `crates/slam-rs-web/src/bin/replay_native.rs`):

- `calib.json`, `imu.csv`, `frames.u8`, `clip.json`: written by `slam-rs clip`; `clip.json` also gets the segment's
  `uptime_epoch_seconds` (for `score.py --traj`), the dataset and the downscale.
- `gt.csv`: `#t_ns,px,py,pz,qx,qy,qz,qw`, world_from_camera of the wide camera (the segment's ARKit poses), for scoring.

Since convert version 3 the layer stores the specific force (+9.81 m/s^2 up at rest), which is what Basalt wants;
older versions stored CoreMotion's sign, so they are refused.

Run (dl-server, from the repo root):
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/catalog_clip.py --video-id 41126458
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import tyro
from jaxtyping import Int64
from numpy import ndarray
from rerun.catalog import CatalogClient
from scipy.spatial.transform import Rotation

CATALOG_URL = "rerun+http://pablo-dl-server.ilish-ruler.ts.net:51235"
DATASET = "dataforge-arkitscenes-small"
CLIPS_ROOT = Path("/home/pablo/data/ipad-slam/clips")
SLAM_RS = Path(__file__).resolve().parents[2]
"""`packages/slam-rs`, the Cargo workspace that builds `slam-rs clip`."""
RIG = "/world/rig_00"
CAM = f"{RIG}/cam_00"
PHONE_NOISE_X05 = (0.0072 * 0.5, 0.0144 * 0.5, 5.1e-6 * 0.5, 2.1e-5 * 0.5)
"""mono-init-r2's phone values x0.5 (gyro and accel noise densities, gyro and accel bias random walks), the multiplier
chosen on the held-out captures of slam-arkitscenes REPORT.md. The segment's own noise model wins if it has one."""
DOWNSCALE = 3


def _rows(table: pa.Table, name: str) -> tuple[Int64[ndarray, "k"], list]:
    """Non-null rows of one column with their video_time, single-instance cells unwrapped."""
    col = table[name]
    valid = col.is_valid()
    t = np.asarray(table["video_time"].filter(valid).cast(pa.int64()), dtype=np.int64)
    vals = [v[0] if isinstance(v, list) and len(v) == 1 else v for v in col.filter(valid).to_pylist()]
    order = np.argsort(t, kind="stable")
    return t[order], [vals[i] for i in order]


def _static(table: pa.Table, name: str) -> object:
    v = table[name].to_pylist()[0]
    return v[0] if isinstance(v, list) and len(v) == 1 else v


def read_inputs(segment: str, out: Path, catalog_url: str, dataset: str, downscale: int) -> None:
    """The VIO inputs with the replay's catalog reader: `slam-rs clip`, built for this checkout."""
    cmd = ["cargo", "run", "--release", "--locked", "--quiet", "-p", "slam-rs-cli", "--features", "catalog", "--"]
    cmd += ["clip", "--catalog", catalog_url, "--dataset", dataset, "--segment", segment, "--cameras", "cam_00"]
    cmd += ["--downscale", str(downscale), "--imu-noise", ",".join(map(repr, PHONE_NOISE_X05)), "--imu-time-shift-ns", "0"]
    subprocess.run([*cmd, "--out", str(out)], cwd=SLAM_RS, check=True)


def ground_truth(segment: str, catalog_url: str, dataset: str) -> tuple[str, dict[str, object]]:
    """`gt.csv` (world_from_camera of the wide camera on video_time) and the segment facts `clip.json` gains."""
    one = CatalogClient(catalog_url).get_dataset(name=dataset).filter_segments(segment)
    st = one.filter_contents([CAM, "/__properties/capture", "/__properties/convert"]).reader(index=None).to_arrow_table()
    if st.num_rows == 0:
        raise ValueError(f"segment {segment} not in {dataset} on {catalog_url}")
    convert_version = str(_static(st, "property:convert:version"))
    if int(convert_version) < 3:
        raise ValueError(f"{segment}: convert version {convert_version} stores CoreMotion's accel sign; reconvert it")
    rig_R_cam = Rotation.from_matrix(np.asarray(_static(st, f"{CAM}:Transform3D:mat3x3"), np.float64).reshape(3, 3).T)
    rig_t_cam = np.asarray(_static(st, f"{CAM}:Transform3D:translation"), np.float64)
    t = one.filter_contents([RIG]).reader(index="video_time").to_arrow_table()
    tp, quat = _rows(t, f"{RIG}:Transform3D:quaternion")
    _, trans = _rows(t, f"{RIG}:Transform3D:translation")
    world_R_rig = Rotation.from_quat(np.asarray(quat, np.float64))
    R_wc = world_R_rig * rig_R_cam
    p_wc = world_R_rig.apply(rig_t_cam) + np.asarray(trans, np.float64)
    gt = ["#t_ns,px,py,pz,qx,qy,qz,qw"]
    gt += [f"{int(t)}," + ",".join(repr(float(x)) for x in (*p, *q)) for t, p, q in zip(tp, p_wc, R_wc.as_quat(), strict=True)]
    facts = {
        "dataset_name": dataset,
        "convert_version": convert_version,
        "uptime_epoch_seconds": float(_static(st, "property:capture:uptime_epoch_seconds")),
        "quarter_turns": int(_static(st, "property:capture:orientation_quarter_turns_ccw")),
        "gt_poses": len(tp),
    }
    return "\n".join(gt) + "\n", facts


def ensure_clip(video_id: str, root: Path = CLIPS_ROOT, catalog_url: str = CATALOG_URL, downscale: int = DOWNSCALE) -> Path:
    """The clip directory, built from the catalog unless a complete one (its `clip.json`) is on disk."""
    out = root / video_id
    if (out / "clip.json").exists():
        return out
    segment = f"arkitscenes__{video_id}"
    gt_csv, facts = ground_truth(segment, catalog_url, DATASET)
    tmp = root / f".{video_id}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    read_inputs(segment, tmp, catalog_url, DATASET, downscale)
    (tmp / "gt.csv").write_text(gt_csv)
    clip = json.loads((tmp / "clip.json").read_text())
    (tmp / "clip.json").write_text(json.dumps({**clip, **facts, "downscale": downscale}, indent=1) + "\n")
    # The directory appears complete or not at all (clip_server.py treats clip.json as the completion mark).
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


@dataclass(frozen=True, slots=True)
class Config:
    video_id: str = "41126458"
    """ARKitScenes video id; the segment is arkitscenes__<id> in dataforge-arkitscenes-small."""
    out_root: Path = CLIPS_ROOT
    catalog_url: str = CATALOG_URL
    force: bool = False
    """Rebuild even when a complete clip exists."""


def main(cfg: Config) -> None:
    out = cfg.out_root / cfg.video_id
    if cfg.force and (out / "clip.json").exists():
        (out / "clip.json").unlink()
    out = ensure_clip(cfg.video_id, cfg.out_root, cfg.catalog_url)
    info = json.loads((out / "clip.json").read_text())
    print(out, info["framesets"], "frames", info["resolution_wh"], "gt poses", info["gt_poses"])


if __name__ == "__main__":
    main(tyro.cli(Config))
