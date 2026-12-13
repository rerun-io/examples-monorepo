"""Cut a 600-frame cam0 slice of a held-out clip (no GT): cut.py <heldout_dir> <start_s> <out_prefix> [n]"""
import json, sys
d, s, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 600
c = json.load(open(f"{d}/clip.json")); t = c["frame_t_ns"]; w, h = c["resolution_wh"][0]
i0 = next(i for i, x in enumerate(t) if x >= t[0] + s * 1e9); sel = t[i0:i0 + n]
with open(f"{d}/cam0_all.u8", "rb") as f, open(f"{out}.u8", "wb") as g:
    f.seek(i0 * w * h); g.write(f.read(len(sel) * w * h))
json.dump({"frame_t_ns": sel, "resolution_wh": [[w, h]]}, open(f"{out}.json", "w"))
lines = [l for l in open(f"{d}/imu.csv") if not l.startswith("#") and l.strip()]
with open(f"{out}_A.csv", "w") as g:
    g.writelines(l for l in lines if sel[0] - 1e9 <= int(l.split(",")[0]) <= sel[-1] + 1e9)
print(out, len(sel))
