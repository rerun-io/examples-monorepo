"""Regression metrics for one replay CSV (mono-harden). Evaluation only: reads GT, never feeds it back.
Usage: python -I metrics.py <run.csv> <gt.json|STATIC|-> --label L --t0-ns T
Prints one JSON line: status fractions, ATE SE(3) over Tracking frames, Sim(3) scale, max speed,
max |position|, false_tracking (Tracking frame with aligned error > 1 m or speed > 5 m/s;
for STATIC: Tracking frame more than 5 cm from the world origin, the device does not move)."""
import argparse, json
import numpy as np

def umeyama(src, dst, with_scale):
    ms, md = src.mean(0), dst.mean(0); xs, xd = src - ms, dst - md
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src)); S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
    Rm = U @ S @ Vt
    s = (D * np.diag(S)).sum() / ((xs ** 2).sum() / len(src)) if with_scale else 1.0
    return s, Rm, md - s * Rm @ ms

ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("gt")
ap.add_argument("--label", default=""); ap.add_argument("--t0-ns", type=int, default=None)
x = ap.parse_args()
a = np.genfromtxt(x.run, delimiter=",", skip_header=1)
t = a[:, 0].astype(np.int64); st = a[:, 1]; p = a[:, 2:5]; ms = a[:, 9]
v = a[:, 10:13] if a.shape[1] >= 13 else np.full((len(a), 3), np.nan)
codes = {int(c): round(float((st == c).mean()), 4) for c in np.unique(st)}
trk = st == 1
spd = np.linalg.norm(v, axis=1)
out = {"label": x.label, "frames": len(st), "status_frac": codes, "tracking": round(float(trk.mean()), 4),
       "max_push_ms": round(float(np.nanmax(ms)), 1), "mean_push_ms": round(float(np.nanmean(ms)), 2)}
fin = trk & np.isfinite(p).all(1)
out["max_speed"] = round(float(np.nanmax(spd[fin])), 3) if fin.any() else None
out["max_pos"] = round(float(np.linalg.norm(p[fin], axis=1).max()), 3) if fin.any() else None
t0 = x.t0_ns if x.t0_ns is not None else int(t.min())
out["first_tracking_s"] = round(float((t[np.argmax(trk)] - t0) / 1e9), 3) if trk.any() else None
false = bool((~np.isfinite(p[trk]).all(1)).any()) or bool((spd[fin] > 5.0).any())
if x.gt == "STATIC":
    drift = np.linalg.norm(p[fin], axis=1)
    false = false or bool((drift > 0.05).any())
elif x.gt != "-" and fin.sum() >= 10:
    rows = np.asarray(json.load(open(x.gt))["rows"], dtype=np.float64)
    gt_t, gt_p = rows[:, 0].astype(np.int64), rows[:, 1:4]
    sel = fin & (t >= gt_t[0]) & (t <= gt_t[-1])
    tt, idx = np.unique(t[sel], return_index=True)
    est = p[sel][idx]; sp = spd[sel][idx]
    gp = np.stack([np.interp(tt, gt_t, gt_p[:, j]) for j in range(3)], 1)
    s, Rm, tr = umeyama(est, gp, False)
    err = np.linalg.norm(gp - (Rm @ est.T).T - tr, axis=1)
    s7, R7, t7 = umeyama(est, gp, True)
    out.update(n_eval=len(tt), ate_se3=round(float(np.sqrt((err ** 2).mean())), 4), scale=round(float(s7), 4),
               max_err=round(float(err.max()), 3))
    false = false or bool((err > 1.0).any())
out["false_tracking"] = false
print(json.dumps(out))
