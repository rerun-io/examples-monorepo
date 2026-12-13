"""Score a `replay_native` trajectory CSV against a clip's gt.csv (the segment's ARKit poses): tracked %, first tracking,
track ms p50/p95, and ATE RMSE after an SE(3) Umeyama alignment (no scale) with 5 ms nearest-time association.

The reference is ARKit's own VIO, not motion capture. Mono runs may restart (a new world at the origin): the
trajectory is split into worlds at a status 4/6 between tracked rows or a jump over 0.5 m in 1/30 s, and the main
world (most tracked rows) is scored, as in slam-arkitscenes/scripts/score.py. `--traj` also scores against Apple's
10 Hz lowres_wide.traj, the reference of slam-arkitscenes REPORT.md.

Run:
    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/score.py <out.csv> <clip_dir> [--traj <id>.traj] [--time <out.time>]
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from jaxtyping import Float64, Int64
from numpy import ndarray
from scipy.spatial.transform import Rotation

MAX_DIFF_NS = 5_000_000


def umeyama_se3(src: Float64[ndarray, "n 3"], dst: Float64[ndarray, "n 3"]) -> tuple[Float64[ndarray, "3 3"], Float64[ndarray, "3"]]:
    """R, t minimizing |R src + t - dst| (Umeyama 1991 without scale)."""
    ms, md = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((dst - md).T @ (src - ms) / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    return R, md - R @ ms


def mono_worlds(t: Int64[ndarray, "n"], status: Int64[ndarray, "n"], p: Float64[ndarray, "n 3"]) -> list[Int64[ndarray, "k"]]:
    """Row indices of each world's tracked rows."""
    worlds: list[list[int]] = [[]]
    restart, last = False, None
    for i in range(len(t)):
        if status[i] in (4, 6):
            restart = True
        if status[i] != 1 or not np.all(np.isfinite(p[i])):
            continue
        jump = last is not None and np.linalg.norm(p[i] - p[last]) > 0.5 and t[i] - t[last] < 34_000_000
        if worlds[-1] and (restart or jump):
            worlds.append([])
        worlds[-1].append(i)
        restart, last = False, i
    return [np.array(w, np.int64) for w in worlds if w]


def ate(ref_t: Int64[ndarray, "m"], ref_p: Float64[ndarray, "m 3"], t: Int64[ndarray, "n"], p: Float64[ndarray, "n 3"]) -> dict:
    """5 ms nearest association, then SE(3) alignment of the estimate onto the reference."""
    j = np.searchsorted(ref_t, t).clip(1, len(ref_t) - 1)
    j = np.where(np.abs(ref_t[j - 1] - t) < np.abs(ref_t[j] - t), j - 1, j)
    ok = np.abs(ref_t[j] - t) <= MAX_DIFF_NS
    if ok.sum() < 10:
        return {"associated": int(ok.sum())}
    R, tt = umeyama_se3(p[ok], ref_p[j[ok]])
    d = np.linalg.norm(p[ok] @ R.T + tt - ref_p[j[ok]], axis=1)
    return {"associated": int(ok.sum()), "ate_rmse_m": float(np.sqrt(np.mean(d**2))), "ate_median_m": float(np.median(d)), "ate_max_m": float(d.max())}


def read_traj(path: Path, epoch_s: float) -> tuple[Int64[ndarray, "m"], Float64[ndarray, "m 3"]]:
    """lowres_wide.traj (uptime s, camera_from_world rotvec, translation) -> camera centres on video_time."""
    a = np.loadtxt(path)
    r_wc = Rotation.from_rotvec(a[:, 1:4]).inv()
    return np.round((a[:, 0] - epoch_s) * 1e9).astype(np.int64), -r_wc.apply(a[:, 4:7])


@dataclass(frozen=True, slots=True)
class Config:
    est: tyro.conf.Positional[Path]
    """replay_native output CSV (t_ns,status,tx,ty,tz,qx,qy,qz,qw,ms,...) or a `slam-rs replay --out` / SlamNative
    poses.csv (#t_ns,p_x,p_y,p_z,q_w,q_x,q_y,q_z: tracked rows only, no per-frame time)."""
    clip: tyro.conf.Positional[Path]
    """Clip directory with clip.json and gt.csv."""
    traj: Path | None = None
    """Optional Apple lowres_wide.traj, for comparison with slam-arkitscenes REPORT.md."""
    time: Path | None = None
    """Optional /usr/bin/time JSON of the run, for frames per second and peak RSS."""


def main(cfg: Config) -> dict:
    clip = json.loads((cfg.clip / "clip.json").read_text())
    n_frames, frame_t0 = clip["framesets"], clip["frame_t_ns"][0]
    if cfg.est.read_text().startswith("#t_ns,p_x"):
        a = np.loadtxt(cfg.est, delimiter=",", comments="#", ndmin=2)
        t, status, p, ms = a[:, 0].astype(np.int64), np.ones(len(a), np.int64), a[:, 1:4], np.full(1, np.nan)
    else:
        d = np.genfromtxt(cfg.est, delimiter=",", names=True)
        t, status = d["t_ns"].astype(np.int64), d["status"].astype(np.int64)
        p, ms = np.stack([d["tx"], d["ty"], d["tz"]], 1), d["ms"]
    worlds = mono_worlds(t, status, p)
    tracked = int(sum(len(w) for w in worlds))
    out: dict = {"frames_fed": n_frames, "tracked_frames": tracked, "tracked_pct": 100.0 * tracked / n_frames,
                 "status1_rows": int((status == 1).sum()), "worlds": len(worlds), "world_sizes": [int(len(w)) for w in worlds],
                 "first_tracking_s": float((t[worlds[0][0]] - frame_t0) / 1e9) if worlds else None,
                 "track_ms_p50": float(np.percentile(ms, 50)), "track_ms_p95": float(np.percentile(ms, 95)),
                 "track_ms_mean": float(ms.mean())}
    if worlds:
        w = max(worlds, key=len)
        out["main_world_pct"] = 100.0 * len(w) / n_frames
        g = np.loadtxt(cfg.clip / "gt.csv", delimiter=",", comments="#")
        out["vs_gt_csv_60hz"] = ate(g[:, 0].astype(np.int64), g[:, 1:4], t[w], p[w])
        if cfg.traj is not None:
            out["vs_lowres_wide_traj_10hz"] = ate(*read_traj(cfg.traj, clip["uptime_epoch_seconds"]), t[w], p[w])
    if cfg.time is not None:
        tm = json.loads(cfg.time.read_text())
        out.update(wall_s=tm["elapsed_s"], cpu_s=tm["user_s"] + tm["sys_s"], fps=n_frames / tm["elapsed_s"], peak_rss_mb=tm["maxrss_kb"] / 1024)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(tyro.cli(Config))
