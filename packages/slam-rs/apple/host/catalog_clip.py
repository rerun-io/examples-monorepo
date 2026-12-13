"""One ARKitScenes segment, read from the Rerun catalog, as a slam-rs mono clip for `replay_native` and the iPad.

Output files (the format of `crates/slam-rs-web/src/bin/replay_native.rs`):

- `calib.json`: Basalt `{"value0": ...}`, the wide camera area-downscaled 3x (pinhole-radtan8), `T_imu_cam` from the
  quarter-turn rule with zero translation, and mono-init-r2's phone IMU noise x0.5.
- `imu.csv`: `#t_ns,gyro_x..z,accel_x..z` on the gyro stamps, accel linearly interpolated onto them.
- `clip.json`: `frame_t_ns`, `resolution_wh`, `framesets` and segment facts.
- `frames.u8`: gray8 frames, tightly packed, concatenated.
- `gt.csv`: `#t_ns,px,py,pz,qx,qy,qz,qw`, world_from_camera of the wide camera (the segment's ARKit poses).

Why no accel negation: since convert version 3 the layer stores the specific force (+9.81 m/s^2 up at rest), which is
what Basalt wants. Older versions stored CoreMotion's sign; `check_imu` refuses such a segment.
Why the rule and not only the layer: rig_R_imu = Rz((3 - q) * 90 deg) * Rx(180 deg) was fitted on the gyro against the
ARKit poses (slam-arkitscenes REPORT.md). Version 3 stores the same rotation; `check_imu` asserts that they agree.

Run (dl-server, from the repo root):
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/catalog_clip.py --video-id 41126458
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import tyro
from jaxtyping import Float64, Int64, UInt8
from numpy import ndarray
from rerun.catalog import CatalogClient
from scipy.spatial.transform import Rotation

CATALOG_URL = "rerun+http://pablo-dl-server.ilish-ruler.ts.net:51235"
DATASET = "dataforge-arkitscenes-small"
CLIPS_ROOT = Path("/home/pablo/data/ipad-slam/clips")
RIG = "/world/rig_00"
CAM = f"{RIG}/cam_00"
PHONE_NOISE_X05 = {"gyro_noise_std": 0.0072 * 0.5, "accel_noise_std": 0.0144 * 0.5, "gyro_bias_std": 5.1e-6 * 0.5, "accel_bias_std": 2.1e-5 * 0.5}
"""mono-init-r2's phone values x0.5, the multiplier chosen on the held-out captures of slam-arkitscenes REPORT.md."""
DOWNSCALE = 3


@dataclass(frozen=True, slots=True)
class Segment:
    """What a mono clip needs from one catalog segment, on video_time (ns)."""

    segment_id: str
    quarter_turns: int
    uptime_epoch_seconds: float
    convert_version: str
    layer_rig_quat_imu_xyzw: Float64[ndarray, "4"]
    frame_t_ns: Int64[ndarray, "n"]
    samples: list[bytes]
    image_from_camera: Float64[ndarray, "3 3"]
    """Median over the frames (autofocus moves it slightly)."""
    distortion8: Float64[ndarray, "8"]
    """OpenCV k1 k2 p1 p2 k3 k4 k5 k6 of dataforge's brown_conrady fit, median over the frames."""
    rig_from_cam: Float64[ndarray, "4 4"]
    gyro_t_ns: Int64[ndarray, "g"]
    gyro: Float64[ndarray, "g 3"]
    accel_t_ns: Int64[ndarray, "a"]
    accel: Float64[ndarray, "a 3"]
    pose_t_ns: Int64[ndarray, "p"]
    world_quat_rig_xyzw: Float64[ndarray, "p 4"]
    world_t_rig: Float64[ndarray, "p 3"]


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


def fetch_segment(video_id: str, catalog_url: str = CATALOG_URL, dataset: str = DATASET) -> Segment:
    """Two catalog round-trips: the static facts, then every temporal row the clip needs."""
    ds = CatalogClient(catalog_url).get_dataset(name=dataset)
    seg = f"arkitscenes__{video_id}"
    one = ds.filter_segments(seg)
    st = one.filter_contents([f"{RIG}/imu_00", CAM, "/__properties/capture", "/__properties/convert"]).reader(index=None).to_arrow_table()
    if st.num_rows == 0:
        raise ValueError(f"segment {seg} not in {dataset} on {catalog_url}")
    rig_from_cam = np.eye(4)
    rig_from_cam[:3, :3] = np.asarray(_static(st, f"{CAM}:Transform3D:mat3x3"), np.float64).reshape(3, 3).T
    rig_from_cam[:3, 3] = np.asarray(_static(st, f"{CAM}:Transform3D:translation"), np.float64)
    ents = [f"{RIG}/imu_00/accel", f"{RIG}/imu_00/gyro", RIG, f"{CAM}/pinhole", f"{CAM}/pinhole/video"]
    t = one.filter_contents(ents).reader(index="video_time").to_arrow_table()
    tv, samples = _rows(t, f"{CAM}/pinhole/video:VideoStream:sample")
    _, Ks = _rows(t, f"{CAM}/pinhole:Pinhole:image_from_camera")
    _, dists = _rows(t, f"{CAM}/pinhole:simplecv.components.DistortionCoefficients")
    tg, gyro = _rows(t, f"{RIG}/imu_00/gyro:Scalars:scalars")
    ta, accel = _rows(t, f"{RIG}/imu_00/accel:Scalars:scalars")
    tp, quat = _rows(t, f"{RIG}:Transform3D:quaternion")
    _, trans = _rows(t, f"{RIG}:Transform3D:translation")
    return Segment(
        segment_id=seg,
        quarter_turns=int(_static(st, "property:capture:orientation_quarter_turns_ccw")),
        uptime_epoch_seconds=float(_static(st, "property:capture:uptime_epoch_seconds")),
        convert_version=str(_static(st, "property:convert:version")),
        layer_rig_quat_imu_xyzw=np.asarray(_static(st, f"{RIG}/imu_00:Transform3D:quaternion"), np.float64),
        frame_t_ns=tv,
        samples=[bytes(np.asarray(s, np.uint8)) for s in samples],
        image_from_camera=np.median(np.array([np.asarray(k, np.float64).reshape(3, 3).T for k in Ks]), axis=0),
        distortion8=np.median(np.array([np.asarray(d, np.float64)[:8] for d in dists]), axis=0),
        rig_from_cam=rig_from_cam,
        gyro_t_ns=tg,
        gyro=np.asarray(gyro, np.float64),
        accel_t_ns=ta,
        accel=np.asarray(accel, np.float64),
        pose_t_ns=tp,
        world_quat_rig_xyzw=np.asarray(quat, np.float64),
        world_t_rig=np.asarray(trans, np.float64),
    )


def rig_R_imu_rule(quarter_turns: int) -> Rotation:
    """CoreMotion device axes into the upright-baked OpenCV camera axes (REPORT.md, IMU calibration item 2)."""
    return Rotation.from_euler("z", (3 - quarter_turns) * 90, degrees=True) * Rotation.from_euler("x", 180, degrees=True)


@dataclass(frozen=True, slots=True)
class ImuCheck:
    """The two facts the clip relies on, measured on the segment itself."""

    layer_vs_rule_deg: float
    """Angle between the layer's rig_T_imu rotation and the quarter-turn rule."""
    mean_accel_world: list[float]
    """Mean accel rotated into the ARKit world (z up) with the rule and the ARKit poses: +9.8 on z = specific force."""
    gyro_fit_vs_rule_deg: float
    """Rotation fitted from the gyro to the ARKit pose rates, compared with the rule."""
    gyro_rate_corr: list[float]
    """Per-axis correlation of the rotated gyro with the ARKit pose rates."""


def check_imu(s: Segment) -> ImuCheck:
    rule = rig_R_imu_rule(s.quarter_turns)
    layer_deg = float(np.degrees((rule.inv() * Rotation.from_quat(s.layer_rig_quat_imu_xyzw)).magnitude()))
    R_wr = Rotation.from_quat(s.world_quat_rig_xyzw)
    near = np.searchsorted(s.pose_t_ns, s.accel_t_ns).clip(0, len(s.pose_t_ns) - 1)
    mean_world = (R_wr[near] * rule).apply(s.accel).mean(axis=0)
    dt = np.diff(s.pose_t_ns) / 1e9
    rate = (R_wr[:-1].inv() * R_wr[1:]).as_rotvec() / dt[:, None]
    mid = (s.pose_t_ns[:-1] + s.pose_t_ns[1:]) // 2
    g = np.stack([np.interp(mid, s.gyro_t_ns, s.gyro[:, k]) for k in range(3)], axis=1)
    ok = dt < 0.03
    fit, _ = Rotation.align_vectors(rate[ok], g[ok])
    gr = rule.apply(g[ok])
    return ImuCheck(
        layer_vs_rule_deg=layer_deg,
        mean_accel_world=[float(x) for x in mean_world],
        gyro_fit_vs_rule_deg=float(np.degrees((fit.inv() * rule).magnitude())),
        gyro_rate_corr=[float(np.corrcoef(gr[:, k], rate[ok][:, k])[0, 1]) for k in range(3)],
    )


def decode_gray(samples: list[bytes], downscale: int, threads: int = 8) -> UInt8[ndarray, "n h w"]:
    """AV1 samples -> gray8, area-downscaled in one swscale call (the same call as slam-rs's catalog feed)."""
    ctx = av.CodecContext.create("libdav1d", "r")
    ctx.thread_count = threads
    out: list[np.ndarray] = []

    def take(frames: list[av.VideoFrame]) -> None:
        for fr in frames:
            g = fr.reformat(width=fr.width // downscale, height=fr.height // downscale, format="gray8", interpolation="AREA")
            plane = g.planes[0]
            out.append(np.frombuffer(plane, np.uint8).reshape(g.height, plane.line_size)[:, : g.width].copy())

    for s in samples:
        take(ctx.decode(av.Packet(s)))
    take(ctx.decode(None))
    return np.stack(out)


@dataclass(frozen=True, slots=True)
class Clip:
    calib: dict
    clip: dict
    imu_csv: str
    gt_csv: str
    frames: UInt8[ndarray, "n h w"] = field(repr=False)


def build_clip(s: Segment, downscale: int = DOWNSCALE) -> Clip:
    check = check_imu(s)
    if int(s.convert_version) < 3 or check.mean_accel_world[2] < 9.0 or check.layer_vs_rule_deg > 2.0:
        raise ValueError(f"{s.segment_id}: IMU layer is not the fixed convention (convert {s.convert_version}): {check}")
    frames = decode_gray(s.samples, downscale)
    if len(frames) != len(s.frame_t_ns):
        raise ValueError(f"{s.segment_id}: decoded {len(frames)} frames for {len(s.frame_t_ns)} samples")
    _, h, w = frames.shape

    keep = (s.gyro_t_ns >= s.accel_t_ns[0]) & (s.gyro_t_ns <= s.accel_t_ns[-1])
    t_imu = s.gyro_t_ns[keep]
    acc = np.stack([np.interp(t_imu, s.accel_t_ns, s.accel[:, k]) for k in range(3)], axis=1)
    rows = ["#t_ns,gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z"]
    rows += [f"{int(t)}," + ",".join(repr(float(x)) for x in (*g, *a)) for t, g, a in zip(t_imu, s.gyro[keep], acc, strict=True)]
    imu_rate = float(1e9 / np.median(np.diff(t_imu)))

    K, (k1, k2, p1, p2, k3, k4, k5, k6), d = s.image_from_camera, s.distortion8, downscale
    # Pixel centres map (c + 0.5) / d - 0.5 under area downscaling; the normalized distortion does not change.
    cam = {"camera_type": "pinhole-radtan8", "intrinsics": {
        "fx": K[0, 0] / d, "fy": K[1, 1] / d, "cx": (K[0, 2] + 0.5) / d - 0.5, "cy": (K[1, 2] + 0.5) / d - 0.5,
        "k1": k1, "k2": k2, "p1": p1, "p2": p2, "k3": k3, "k4": k4, "k5": k5, "k6": k6, "rpmax": 0.0}}
    imu_R_cam = rig_R_imu_rule(s.quarter_turns).inv() * Rotation.from_matrix(s.rig_from_cam[:3, :3])
    q = imu_R_cam.as_quat()
    T_imu_cam = {"px": 0.0, "py": 0.0, "pz": 0.0, "qx": q[0], "qy": q[1], "qz": q[2], "qw": q[3]}
    calib = {"value0": {"T_imu_cam": [T_imu_cam], "intrinsics": [cam], "resolution": [[w, h]], "vignette": [],
                        "calib_accel_bias": [0.0] * 9, "calib_gyro_bias": [0.0] * 12, "imu_update_rate": imu_rate,
                        **{k: [v] * 3 for k, v in PHONE_NOISE_X05.items()}, "cam_time_offset_ns": 0, "gravity_ms2": 9.81}}
    calib = json.loads(json.dumps(calib, default=float))

    R_wc = Rotation.from_quat(s.world_quat_rig_xyzw) * Rotation.from_matrix(s.rig_from_cam[:3, :3])
    p_wc = Rotation.from_quat(s.world_quat_rig_xyzw).apply(s.rig_from_cam[:3, 3]) + s.world_t_rig
    gt = ["#t_ns,px,py,pz,qx,qy,qz,qw"]
    gt += [f"{int(t)}," + ",".join(repr(float(x)) for x in (*p, *qq)) for t, p, qq in zip(s.pose_t_ns, p_wc, R_wc.as_quat(), strict=True)]

    ft = s.frame_t_ns
    clip = {
        "segment_id": s.segment_id, "dataset_name": DATASET, "convert_version": s.convert_version, "num_cameras": 1,
        "resolution_wh": [[w, h]], "framesets": len(ft), "frame_t_ns": [int(x) for x in ft], "imu_samples": len(rows) - 1,
        "uptime_epoch_seconds": s.uptime_epoch_seconds, "quarter_turns": s.quarter_turns, "imu_rate_hz": imu_rate,
        "downscale": downscale, "wide_gaps_over_20ms": int((np.diff(ft) > 20_000_000).sum()), "gt_poses": len(s.pose_t_ns),
        "imu_check": {k: getattr(check, k) for k in ImuCheck.__slots__},
    }
    return Clip(calib=calib, clip=clip, imu_csv="\n".join(rows) + "\n", gt_csv="\n".join(gt) + "\n", frames=frames)


def write_clip(c: Clip, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "calib.json").write_text(json.dumps(c.calib, indent=1) + "\n")
    (out / "imu.csv").write_text(c.imu_csv)
    (out / "gt.csv").write_text(c.gt_csv)
    tmp = out / "frames.u8.tmp"
    c.frames.tofile(tmp)
    tmp.replace(out / "frames.u8")
    # clip.json last: its presence marks a complete clip (clip_server.py relies on that).
    (out / "clip.json").write_text(json.dumps(c.clip, indent=1) + "\n")


def ensure_clip(video_id: str, root: Path = CLIPS_ROOT, catalog_url: str = CATALOG_URL) -> Path:
    """The clip directory, built from the catalog unless a complete one is on disk."""
    out = root / video_id
    if not (out / "clip.json").exists():
        write_clip(build_clip(fetch_segment(video_id, catalog_url)), out)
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
    print(out, info["framesets"], "frames", info["resolution_wh"], "imu_check", json.dumps(info["imu_check"]))


if __name__ == "__main__":
    main(tyro.cli(Config))
