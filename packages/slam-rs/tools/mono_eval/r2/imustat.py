"""imustat.py <imu.csv> [step_s]: the guard's binned 0.5 s statistics (20 ms bins) every step_s, to see which test a stretch passes."""
import sys, numpy as np
d = np.loadtxt(sys.argv[1], delimiter=",", comments="#"); step = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
t = d[:, 0] * 1e-9; g = d[:, 1:4]; a = np.linalg.norm(d[:, 4:7], axis=1)
for te in np.arange(t[0] + 0.5, t[-1], step):
    m = (t >= te - 0.5) & (t <= te); tt = t[m]; bins = np.floor((tt - tt[0]) / 0.02).astype(int)
    G = np.array([g[m][bins == b].mean(0) for b in np.unique(bins)]); A = np.array([a[m][bins == b].mean() for b in np.unique(bins)])
    print(f"{te - t[0]:6.2f} gyro_rms {np.sqrt((G**2).sum(1).mean()):.3f} acc_std {A.std():.3f}")
