"""Path length over consecutive Tracking frames, status fractions, restarts: pathlen.py run.csv"""
import sys, numpy as np
a = np.genfromtxt(sys.argv[1], delimiter=",", skip_header=1); st = a[:, 1]; p = a[:, 2:5]
trk = st == 1; both = trk[1:] & trk[:-1]
L = np.linalg.norm(np.diff(p, axis=0), axis=1)[both].sum()
codes = {int(c): round(float((st == c).mean()), 3) for c in np.unique(st)}
sp = np.linalg.norm(a[:, 10:13], axis=1)
print(f"{sys.argv[1].split('/')[-1]}: status {codes} path_while_tracking {L:.1f} m, max speed (Tracking) {np.nanmax(np.where(trk, sp, np.nan)):.2f} m/s, max |p| {np.nanmax(np.linalg.norm(p[trk], axis=1)):.1f} m, max push {np.nanmax(a[:, 9]):.1f} ms")
