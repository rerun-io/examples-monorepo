"""Compare native and node CSVs: status equality and position difference on rows both Tracking-like (1,5,6)."""
import sys, numpy as np
a = np.genfromtxt(sys.argv[1], delimiter=",", skip_header=1); b = np.genfromtxt(sys.argv[2], delimiter=",", skip_header=1)
n = min(len(a), len(b)); a, b = a[:n], b[:n]
eq = (a[:, 1] == b[:, 1]).sum(); m = np.isin(a[:, 1], [1, 5, 6]) & (a[:, 1] == b[:, 1]) & (a[:, 0] == b[:, 0])
d = np.linalg.norm(a[m, 2:5] - b[m, 2:5], axis=1)
print(f"{sys.argv[2].split('/')[-1]}: status equal {eq}/{n}, posed rows {m.sum()}, pos diff max {d.max()*1e3 if len(d) else 0:.2f} mm mean {d.mean()*1e3 if len(d) else 0:.3f} mm, native push max {np.nanmax(a[:, 9]):.1f} ms, node push_frame max {np.nanmax(b[:, 13]):.1f} ms")
