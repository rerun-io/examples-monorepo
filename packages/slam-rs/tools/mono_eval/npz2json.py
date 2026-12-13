"""Convert a fixture gt.npz to the gt_poses.json layout evaluate.py reads."""
import json, sys
import numpy as np
d = np.load(sys.argv[1])
rows = np.column_stack([d["t_ns"], d["position_m"], d["quaternion_wxyz"]]).tolist()
json.dump({"columns": ["t_ns", "px", "py", "pz", "qw", "qx", "qy", "qz"], "rows": rows}, open(sys.argv[2], "w"))
