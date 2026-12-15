"""Summarize the K1 slam-rs before/after ABAB bench (logs/k1_slamrs_2x_2026-12-15/*.out)."""

import json
import re
import statistics
import sys
from pathlib import Path

logdir = Path(sys.argv[1])
rows = []
for out in sorted(logdir.glob("r*_*_*.out")):
    rep, lane, build = out.stem.split("_")
    text = out.read_text()
    m = re.search(r"^\{\n.*?^\}", text, re.S | re.M)
    safe = re.search(r"^\[safe\] (\{.*\})$", text, re.M)
    if not m or not safe:
        rows.append({"run": out.stem, "missing": True})
        continue
    d, s = json.loads(m.group(0)), json.loads(safe.group(1))
    rows.append(
        {
            "run": out.stem, "rep": rep, "lane": lane, "build": build, "tracked": d["tracked"], "frames_in": d["frames_in"],
            "resets": d["resets"], "errors": d["errors"], "hz": d["max_achievable_hz"], "mean_ms": d["track_mean_ms"],
            "p50_ms": d["track_p50_ms"], "p95_ms": d["track_p95_ms"], "wall_s": d["wall_s"],
            "traj": tuple(repr(d[k]) for k in ("pose_drift_mm", "pose_std_mm", "max_excursion_mm", "drift_m_per_min", "yaw_drift_deg")),
            "drift_mm": d["pose_drift_mm"], "peak": s["peak"], "aborted": s["aborted"], "kernel": s["kernel_error_lines"],
        }
    )

print("| Run | Tracked | Resets | Errors | Hz (1000/mean) | mean ms | p50 ms | p95 ms | drift mm | peak CPU/GPU/NSP °C | kernel lines |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
for r in rows:
    if r.get("missing"):
        print(f"| {r['run']} | missing | | | | | | | | | |")
        continue
    p = r["peak"]
    print(f"| {r['run']} | {r['tracked']}/{r['frames_in']} | {r['resets']} | {r['errors']} | {r['hz']:.1f} | {r['mean_ms']:.3f} | {r['p50_ms']:.3f} | {r['p95_ms']:.3f} | "
          f"{r['drift_mm']:.4f} | {p['cpu']:.1f} / {p['gpu']:.1f} / {p['nsp']:.1f} | {len(r['kernel'])} |")

print()
ok = [r for r in rows if not r.get("missing")]
for lane in ("cpu", "gpu"):
    agg = {}
    for build in ("before", "after"):
        rs = [r for r in ok if r["lane"] == lane and r["build"] == build]
        if not rs:
            continue
        agg[build] = {
            "n": len(rs), "hz_mean": statistics.mean(r["hz"] for r in rs), "mean_ms": statistics.mean(r["mean_ms"] for r in rs),
            "p50_ms": statistics.median(r["p50_ms"] for r in rs), "p95_ms": statistics.median(r["p95_ms"] for r in rs),
            "trajs": {r["traj"] for r in rs}, "peak_cpu": max(r["peak"]["cpu"] for r in rs), "peak_gpu": max(r["peak"]["gpu"] for r in rs),
            "peak_nsp": max(r["peak"]["nsp"] for r in rs),
        }
        a = agg[build]
        print(f"{lane} {build}: n={a['n']} Hz mean={a['hz_mean']:.1f} mean_ms={a['mean_ms']:.3f} p50 med={a['p50_ms']:.3f} p95 med={a['p95_ms']:.3f} "
              f"distinct trajectory stats={len(a['trajs'])} peaks={a['peak_cpu']:.1f}/{a['peak_gpu']:.1f}/{a['peak_nsp']:.1f}")
    if "before" in agg and "after" in agg:
        b, a = agg["before"], agg["after"]
        same = b["trajs"] == a["trajs"] and len(b["trajs"]) == 1
        print(f"{lane} speed-up after/before (mean track ms): {b['mean_ms'] / a['mean_ms']:.3f}x; Hz {a['hz_mean'] / b['hz_mean']:.3f}x; "
              f"p50 {b['p50_ms'] / a['p50_ms']:.3f}x; p95 {b['p95_ms'] / a['p95_ms']:.3f}x; trajectory stats bit-identical before==after: {same}")
        print(f"   before stats: {sorted(b['trajs'])}")
        print(f"   after  stats: {sorted(a['trajs'])}")
