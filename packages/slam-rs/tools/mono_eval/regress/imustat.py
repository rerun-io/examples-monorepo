"""Binned gyro RMS / accel-norm std over 0.5 s windows (same rule as guard.rs): imustat.py imu.csv t0_s t1_s"""
import sys, numpy as np
a = np.loadtxt(sys.argv[1], delimiter=",", comments="#"); t = a[:, 0] / 1e9
t0 = t[0] + float(sys.argv[2]); t1 = t[0] + float(sys.argv[3])
for te in np.arange(t0 + 0.5, t1, 0.5):
    m = (t >= te - 0.5) & (t <= te); b = np.floor((t[m] - t[m][0]) / 0.02)
    g = np.array([a[m][b == k, 1:4].mean(0) for k in np.unique(b)]); an = np.array([np.linalg.norm(a[m][b == k, 4:7], axis=1).mean() for k in np.unique(b)])
    print(f"{te - t[0]:6.1f}s gyro_rms={np.sqrt((g**2).sum(1).mean()):.3f} acc_std={an.std():.3f}")
