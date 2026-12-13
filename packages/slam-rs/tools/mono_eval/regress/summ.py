"""Compact table from runs/<tag>.jsonl files: summ.py tag1 [tag2 ...]."""
import json, sys
rows = {}
for tag in sys.argv[1:]:
    for l in open(f"/tmp/simplerecon-ios-web/mono-harden/runs/{tag}.jsonl"):
        if l.strip().startswith("{"):
            d = json.loads(l); rows.setdefault(d["label"], {})[tag] = d
def f(d):
    if "identical_to_E5_native_cam2" in d: return f"identical={d['identical_to_E5_native_cam2']}"
    sf = " ".join(f"{k}:{v:.2f}" for k, v in d["status_frac"].items())
    return (f"[{sf}] ate={d.get('ate_se3')} s={d.get('scale')} vmax={d.get('max_speed')} pmax={d.get('max_pos')} "
            f"t1={d.get('first_tracking_s')} push={d['max_push_ms']} FALSE={d['false_tracking']} {d.get('extra','')}")
for k in sorted(rows):
    for tag in sys.argv[1:]:
        if tag in rows[k]: print(f"{k:10s} {tag:8s} {f(rows[k][tag])}")
