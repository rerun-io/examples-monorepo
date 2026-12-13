"""Score a replay_native trajectory CSV against mocap ground truth (harness only).

Usage: python -I evaluate.py <out.csv> <gt_poses.json> [--label L] [--imu imu.csv]
Prints one JSON line: init time after motion start, tracking fraction after init,
ATE RMSE after SE(3) and Sim(3) alignment, Sim(3) scale, scale per 5 s window.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[2, 2] = -1
    r = u @ s @ vt
    var_s = (xs**2).sum() / len(src)
    c = (d * np.diag(s)).sum() / var_s if with_scale else 1.0
    t = mu_d - c * r @ mu_s
    return c, r, t


def ate(est, gt, with_scale):
    c, r, t = umeyama(est, gt, with_scale)
    err = gt - (c * (r @ est.T).T + t)
    return float(np.sqrt((err**2).sum(1).mean())), float(c)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("traj")
    p.add_argument("gt")
    p.add_argument("--label", default="")
    x = p.parse_args()
    d = np.genfromtxt(x.traj, delimiter=",", names=True)
    g = np.asarray(json.loads(Path(x.gt).read_text())["rows"], dtype=np.float64)
    gt_t, gt_p = g[:, 0], g[:, 1:4]
    t = d["t_ns"]
    status = d["status"].astype(int)
    # Motion start (GT used in the harness only): first time GT speed over 0.5 s exceeds 5 cm/s.
    speed = np.linalg.norm(np.diff(gt_p, axis=0), axis=1) / np.diff(gt_t) * 1e9
    k = int(np.ceil(0.5 * len(gt_t) / ((gt_t[-1] - gt_t[0]) * 1e-9)))
    smooth = np.convolve(speed, np.ones(k) / k, mode="same")
    moving = np.nonzero(smooth > 0.05)[0]
    motion_start = gt_t[moving[0]] if len(moving) else gt_t[0]
    trk = status == 1
    res = {"label": x.label, "frames": int(len(t)), "tracking_frames": int(trk.sum()),
           "motion_start_s": float((motion_start - t[0]) * 1e-9), "ms_per_frame": float(np.mean(d["ms"]))}
    if not trk.any():
        res["initialised"] = False
        print(json.dumps(res))
        return
    first = int(np.argmax(trk))
    res["initialised"] = True
    res["init_time_s"] = float((t[first] - t[0]) * 1e-9)
    res["init_after_motion_s"] = float((t[first] - motion_start) * 1e-9)
    res["tracking_fraction_after_init"] = float(trk[first:].mean())
    sel = trk & (t >= gt_t[0]) & (t <= gt_t[-1])
    est = np.stack([d["tx"][sel], d["ty"][sel], d["tz"][sel]], 1)
    gtp = np.stack([np.interp(t[sel], gt_t, gt_p[:, i]) for i in range(3)], 1)
    finite = np.isfinite(est).all(1)
    est, gtp, ts = est[finite], gtp[finite], t[sel][finite]
    res["ate_se3_m"], _ = ate(est, gtp, False)
    res["ate_sim3_m"], res["sim3_scale"] = ate(est, gtp, True)
    res["gt_path_m"] = float(np.linalg.norm(np.diff(gtp, axis=0), axis=1).sum())
    res["est_path_m"] = float(np.linalg.norm(np.diff(est, axis=0), axis=1).sum())
    # Scale over time: Sim(3) over each 5 s window of tracked frames.
    win = []
    for w0 in np.arange(ts[0], ts[-1], 5e9):
        m = (ts >= w0) & (ts < w0 + 5e9)
        if m.sum() > 30 and np.ptp(gtp[m], axis=0).max() > 0.1:
            win.append(round(ate(est[m], gtp[m], True)[1], 3))
        else:
            win.append(None)
    res["scale_per_5s"] = win
    print(json.dumps(res))


if __name__ == "__main__":
    main()
