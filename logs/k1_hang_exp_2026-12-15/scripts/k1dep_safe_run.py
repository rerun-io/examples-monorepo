#!/usr/bin/env python3
"""Inference-only guarded runner for the K1 (runs ON the K1, k1-stereo-depth phase 2, 2026-12-15).

Adds to k1_guard_run.py: a kernel-log abort rule (new lines in ~/k1diag/kmsg.log), a hard
wall-clock limit, and a 1 Hz temperature trace. Kills only its own child process group.
"""

import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

ABORT_CPU_C = 97.0
ABORT_GPU_C = 92.0
ABORT_NSP_C = 94.0  # coordinator 2026-12-15: NSP passive trip is 95 C
KMSG = os.path.expanduser("~/k1diag/kmsg.log")
HTP_ERR = re.compile(r"kgsl|adsprpc|fastrpc|cdsp|smmu|Oops|BUG|watchdog|Internal error|Unable to handle|rcu.*stall|soft lockup|hard LOCKUP", re.I)
GPU_EXPECTED = re.compile(r"CP: AHB bus error|err_callback: \d+ callbacks suppressed")
# mode "htpdbg": FastRPC/cDSP dynamic-debug lines are expected; only error-looking ones abort.
DBG_EXPECTED = re.compile(r"adsprpc|fastrpc|cdsp", re.I)
DBG_BAD = re.compile(r"err|fail|fault|crash|timeout|Oops|BUG|watchdog", re.I)


def zone_groups():
    groups = {"cpu": [], "gpu": [], "nsp": []}
    for d in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            name = open(d + "/type").read().strip()
        except OSError:
            continue
        for key, prefix in (("cpu", "cpu"), ("gpu", "gpuss"), ("nsp", "nspss")):
            if name.startswith(prefix):
                groups[key].append(d + "/temp")
    return groups


def read_max(paths):
    vals = []
    for p in paths:
        try:
            vals.append(int(open(p).read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(vals) if vals else 0.0


def main():
    args = sys.argv[1:]
    max_s, mode = 120.0, "htp"
    while args and args[0] != "--":
        if args[0] == "--max-s":
            max_s = float(args[1])
        elif args[0] == "--mode":
            mode = args[1]
        args = args[2:]
    cmd = args[1:]
    groups = zone_groups()
    free_gb = shutil.disk_usage("/").free / 1024**3
    c0, g0, n0 = (read_max(groups[k]) for k in ("cpu", "gpu", "nsp"))
    print(f"[safe] start cpu={c0:.1f} gpu={g0:.1f} nsp={n0:.1f} free_gb={free_gb:.2f} mode={mode} max_s={max_s}", flush=True)
    if free_gb < 1.0 or c0 >= ABORT_CPU_C or g0 >= ABORT_GPU_C or n0 >= ABORT_NSP_C:
        print("[safe] ABORT before start", flush=True)
        return 4
    kpos = os.path.getsize(KMSG)
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, start_new_session=True)
    peak = {"cpu": c0, "gpu": g0, "nsp": n0}
    reason, kernel_lines = None, []

    def scan_kmsg():
        nonlocal kpos
        size = os.path.getsize(KMSG)
        if size <= kpos:
            return []
        with open(KMSG, "rb") as f:
            f.seek(kpos)
            data = f.read(size - kpos).decode("utf-8", "replace")
        kpos = size
        return [ln for ln in data.splitlines() if "irq_count" not in ln and HTP_ERR.search(ln)
                and not (mode == "gpu" and GPU_EXPECTED.search(ln))
                and not (mode == "htpdbg" and DBG_EXPECTED.search(ln) and not DBG_BAD.search(ln))]

    while proc.poll() is None:
        time.sleep(1.0)
        t = time.monotonic() - t0
        c, g, n = (read_max(groups[k]) for k in ("cpu", "gpu", "nsp"))
        peak = {"cpu": max(peak["cpu"], c), "gpu": max(peak["gpu"], g), "nsp": max(peak["nsp"], n)}
        print(f"[trace] t={t:5.1f} cpu={c:.1f} gpu={g:.1f} nsp={n:.1f}", flush=True)
        bad = scan_kmsg()
        kernel_lines += bad
        if c >= ABORT_CPU_C or g >= ABORT_GPU_C or n >= ABORT_NSP_C:
            reason = f"thermal cpu={c:.1f} gpu={g:.1f} nsp={n:.1f}"
        elif bad:
            reason = "kernel: " + bad[0][:200]
        elif t > max_s:
            reason = f"time limit {max_s}s"
        if reason and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    wall = time.monotonic() - t0
    time.sleep(3.0)
    late = scan_kmsg()
    kernel_lines += late
    c1, g1, n1 = (read_max(groups[k]) for k in ("cpu", "gpu", "nsp"))
    meta = {"cmd": cmd, "rc": proc.returncode, "wall_s": round(wall, 2), "aborted": reason,
            "start": {"cpu": c0, "gpu": g0, "nsp": n0}, "peak": peak, "end_3s": {"cpu": c1, "gpu": g1, "nsp": n1},
            "kernel_error_lines": kernel_lines[:20]}
    print("[safe] " + json.dumps(meta), flush=True)
    if reason or kernel_lines:
        return 124
    return int(proc.returncode or 0)


if __name__ == "__main__":
    sys.exit(main())
