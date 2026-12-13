"""Decode the advio-02 module bundle (JPEG frames.bin + index.json + imu.json + calib.json) into replay_native inputs.
Usage: python -I prep_advio.py <bundle_dir> <out_dir>"""
import io, json, sys
import numpy as np
from PIL import Image
src, out = sys.argv[1], sys.argv[2]
c = json.load(open(f"{src}/calib.json")); idx = json.load(open(f"{src}/index.json")); imu = json.load(open(f"{src}/imu.json"))
blob = open(f"{src}/frames.bin", "rb").read()
w, h = c["width"], c["height"]
with open(f"{out}/cam0.u8", "wb") as f:
    for e in idx:
        g = np.asarray(Image.open(io.BytesIO(blob[e["offset"]:e["offset"] + e["length"]])).convert("L"))
        assert g.shape == (h, w), g.shape
        f.write(g.tobytes())
json.dump({"frame_t_ns": [e["t_ns"] for e in idx], "resolution_wh": [[w, h]]}, open(f"{out}/clip.json", "w"))
with open(f"{out}/imu.csv", "w") as f:
    f.write("#t_ns,gx,gy,gz,ax,ay,az\n")
    for r in imu["rows"]:
        f.write(",".join([str(int(r[0]))] + [repr(float(x)) for x in r[1:7]]) + "\n")
qw, qx, qy, qz, tx, ty, tz = c["imuFromCamera_qwxyz_t"]; k = c["intrinsics"]; d = c["distortion"]
cal = {"value0": {
    "T_imu_cam": [{"px": tx, "py": ty, "pz": tz, "qx": qx, "qy": qy, "qz": qz, "qw": qw}],
    "intrinsics": [{"camera_type": "pinhole-radtan8", "intrinsics": {"fx": k["fx"], "fy": k["fy"], "cx": k["cx"], "cy": k["cy"],
        "k1": d[0], "k2": d[1], "p1": d[2], "p2": d[3], "k3": 0.0, "k4": 0.0, "k5": 0.0, "k6": 0.0, "rpmax": 0.0}}],
    "resolution": [[w, h]], "vignette": [],
    "calib_accel_bias": [0.0] * 9, "calib_gyro_bias": [0.0] * 12, "imu_update_rate": float(c["imu_rate_hz"]),
    "accel_noise_std": [0.0144] * 3, "gyro_noise_std": [0.0072] * 3, "accel_bias_std": [2.1e-5] * 3, "gyro_bias_std": [5.1e-6] * 3,
    "cam_time_offset_ns": 0}}
json.dump(cal, open(f"{out}/calib.json", "w"), indent=1)
print(len(idx), "frames", w, h, len(imu["rows"]), "imu rows")
