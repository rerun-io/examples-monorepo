#!/usr/bin/env python3
"""HTP session-start hang experiment, one batch (runs ON the K1; inference only).

A session is one process of our runner: QNN backend + device create, HTP power vote (unless
--profile none), context create from binary, a few frames, teardown. Sessions run one at a
time through k1dep_safe_run.py (aborts at CPU 97 / GPU 92 / NSP 94 C, on kernel driver-error
lines, and at --max-s). Before each session a START marker is appended to
~/k1diag/sessions.log and fsynced, so the last marker on disk names the session that froze.

Usage: k1_hang_batch.py --batch B0 --profile burst [--sessions 30] [--gap 5] [--frames 10]
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

HOME = os.path.expanduser("~")
RUNNER = f"{HOME}/k1-hang/k1_stereo_qnn_v5"
CONTEXT = f"{HOME}/k1-stereo/ctx/stock_448x352_pc_sqnr_head16_ta20.bin"
CLIP = f"{HOME}/slam-rs-speedup-test/daytime_k1.clip"
SAFE = f"{HOME}/k1-hang/k1dep_safe_run.py"
LOG = f"{HOME}/k1diag/sessions.log"
GATE = {"cpu": 93.0, "gpu": 85.0, "nsp": 85.0}  # robot idles at cpu 91-92, gpu ~80 while sitting; aborts stay 97/92/94
QNN_ENV = {
    "LD_LIBRARY_PATH": "/opt/qcom/qirp-sdk/lib/aarch64-oe-linux-gcc11.2:/usr/lib/rfsa/adsp",
    "ADSP_LIBRARY_PATH": "/opt/qcom/qirp-sdk/lib/hexagon-v73/unsigned;/opt/qcom/qirp-sdk/lib/aarch64-oe-linux-gcc11.2;"
                         "/usr/lib/rfsa/adsp;/dsp/cdsp;/dsp/adsp",
}


def mark(line: str) -> None:
    stamp = time.strftime("%F %T") + f".{int(time.time() * 1000) % 1000:03d}"
    text = f"{stamp} {line}\n"
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, text.encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    sys.stdout.write(text)
    sys.stdout.flush()


def temps() -> dict[str, float]:
    out: dict[str, list[float]] = {"cpu": [], "gpu": [], "nsp": []}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            ty = open(z + "/type").read().strip()
            v = int(open(z + "/temp").read()) / 1000
        except (OSError, ValueError):
            continue
        for key, prefix in (("cpu", "cpu"), ("gpu", "gpuss"), ("nsp", "nspss")):
            if ty.startswith(prefix):
                out[key].append(v)
    return {k: max(v) if v else 0.0 for k, v in out.items()}


def ours_running() -> bool:
    r = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "k1_stereo_qnn|k1-slam-rs|qnn-net-run"], capture_output=True)
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", required=True)
    ap.add_argument("--profile", required=True, choices=["burst", "high", "balanced", "power_saver", "none"])
    ap.add_argument("--sessions", type=int, default=30)
    ap.add_argument("--gap", type=float, default=5.0)
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--dyndbg", action="store_true", help="FastRPC dynamic debug is on: expect its kmsg lines")
    a = ap.parse_args()
    cmd = [sys.executable, SAFE, "--mode", "htpdbg" if a.dyndbg else "htp", "--max-s", "60", "--", RUNNER, "replay", "--backend", "htp",
           "--context", CONTEXT, "--clip", CLIP, "--cpus", "0,1,2", "--threads", "2", "--pipeline",
           "--input-norm", "imagenet", "--perf-profile", a.profile, "--max-frames", str(a.frames)]
    env = dict(os.environ, **QNN_ENV)
    mark(f"BATCH {a.batch} BEGIN profile={a.profile} sessions={a.sessions} frames={a.frames} gap={a.gap} dyndbg={a.dyndbg}")
    for n in range(a.start, a.sessions + 1):
        waited = 0.0
        while True:
            t = temps()
            if all(t[k] <= GATE[k] for k in GATE) and not ours_running():
                break
            if waited >= 300:
                mark(f"BATCH {a.batch} STOP gate not reached in 300 s: {t}")
                return 2
            time.sleep(5)
            waited += 5
        up = open("/proc/uptime").read().split()[0]
        mark(f"SESSION {a.batch} {n:02d} START up={up} cpu={t['cpu']:.1f} gpu={t['gpu']:.1f} nsp={t['nsp']:.1f}")
        t0 = time.monotonic()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.monotonic() - t0
        safe = next((ln for ln in r.stdout.splitlines() if ln.startswith("[safe] {")), "")
        res = next((ln for ln in r.stdout.splitlines() if ln.startswith('{"mode"')), "")
        info = json.loads(safe[7:]) if safe else {}
        fps = json.loads(res).get("infer_p50_ms") if res else None
        peak = info.get("peak", {})
        mark(f"SESSION {a.batch} {n:02d} END rc={r.returncode} wall={dt:.2f}s infer_p50_ms={fps} "
             f"aborted={info.get('aborted')} peak={peak} kernel_lines={len(info.get('kernel_error_lines', []))}")
        if r.returncode != 0 or info.get("aborted"):
            mark(f"BATCH {a.batch} STOP session {n:02d} failed: {(r.stdout + r.stderr)[-600:]!r}")
            return 1
        time.sleep(a.gap)
    mark(f"BATCH {a.batch} DONE {a.sessions - a.start + 1} sessions, no hang")
    return 0


if __name__ == "__main__":
    sys.exit(main())
