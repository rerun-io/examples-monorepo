"""Per-frame aligned error of Tracking frames (evaluation only): diag.py run.csv gt.json [step]"""
import json, sys
import numpy as np
sys.argv += [] 
a = np.genfromtxt(sys.argv[1], delimiter=",", skip_header=1)
rows = np.asarray(json.load(open(sys.argv[2]))["rows"]); gt_t = rows[:, 0]; gt_p = rows[:, 1:4]
trk = (a[:, 1] == 1) & np.isfinite(a[:, 2]); t = a[trk, 0]; p = a[trk, 2:5]; v = np.linalg.norm(a[trk, 10:13], axis=1)
g = np.stack([np.interp(t, gt_t, gt_p[:, j]) for j in range(3)], 1)
ms, md = p.mean(0), g.mean(0); U, D, Vt = np.linalg.svd((g - md).T @ (p - ms)); S = np.eye(3)
if np.linalg.det(U) * np.linalg.det(Vt) < 0: S[2, 2] = -1
Rm = U @ S @ Vt; e = np.linalg.norm(g - (Rm @ (p - ms).T).T - md, axis=1)
gv = np.linalg.norm(np.gradient(g, t / 1e9, axis=0), axis=1)
step = int(sys.argv[3]) if len(sys.argv) > 3 else 15
for i in range(0, len(t), step):
    print(f"t={t[i]/1e9:8.2f} err={e[i]:6.2f} |p|={np.linalg.norm(p[i]):6.2f} v={v[i]:5.2f} gt_v={gv[i]:5.2f}")
