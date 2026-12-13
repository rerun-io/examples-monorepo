"""Write *_vis.json copies of Basalt calibs with the visloc-rs phone IMU noise (mono-final.md)."""
import json, sys
VIS = {"accel_noise_std": [0.0144]*3, "gyro_noise_std": [0.0072]*3, "accel_bias_std": [2.1e-5]*3, "gyro_bias_std": [5.1e-6]*3}
for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
    d = json.load(open(src)); d["value0"].update(VIS); json.dump(d, open(dst, "w"))
