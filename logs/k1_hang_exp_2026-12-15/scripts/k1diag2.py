#!/usr/bin/env python3
"""K1 crash-evidence logger v2 (read-only on the system; writes only ~/k1diag/).

Runs ON the K1. Replaces ~/k1diag.sh for the HTP hang experiments (2026-12-15):
- every kernel line from `journalctl -k -f` is appended to ~/k1diag/kmsg.log and fsynced at once;
- a state line every 1 s (CPU/GPU/NSP max, memory, load, Wi-Fi errors) to ~/k1diag/state.log, fsynced.
A line that reached the kernel log before a freeze is therefore on disk unless the freeze is
within the same millisecond.
"""

import glob
import os
import subprocess
import threading
import time

D = os.path.expanduser("~/k1diag")
os.makedirs(D, exist_ok=True)


def append(path: str, line: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def zones() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"cpu": [], "gpu": [], "nsp": []}
    for z in glob.glob("/sys/class/thermal/thermal_zone*"):
        try:
            ty = open(z + "/type").read().strip()
        except OSError:
            continue
        for key, prefix in (("cpu", "cpu"), ("gpu", "gpuss"), ("nsp", "nspss")):
            if ty.startswith(prefix):
                out[key].append(z + "/temp")
    return out


def tmax(paths: list[str]) -> float:
    vals = []
    for p in paths:
        try:
            vals.append(int(open(p).read()) / 1000)
        except (OSError, ValueError):
            pass
    return max(vals) if vals else float("nan")


def state_loop() -> None:
    z = zones()
    while True:
        mem = next((ln.split()[1] for ln in open("/proc/meminfo") if ln.startswith("MemAvailable")), "?")
        load = " ".join(open("/proc/loadavg").read().split()[:3])
        net = next((ln.split() for ln in open("/proc/net/dev") if "wlan0" in ln), None)
        nd = f"rxerr={net[3]} txerr={net[11]}" if net else ""
        up = open("/proc/uptime").read().split()[0]
        t = time.strftime("%F %T") + f".{int(time.time() * 1000) % 1000:03d}"
        append(f"{D}/state.log", f"{t} up={up} cpu={tmax(z['cpu']):.1f} gpu={tmax(z['gpu']):.1f} "
                                 f"nsp={tmax(z['nsp']):.1f} memavail_kb={mem} load={load} {nd}\n")
        time.sleep(1)


threading.Thread(target=state_loop, daemon=True).start()
p = subprocess.Popen(["journalctl", "-k", "-f", "-n", "0", "-o", "short-precise"], stdout=subprocess.PIPE, text=True)
append(f"{D}/kmsg.pid", "")
open(f"{D}/kmsg.pid", "w").write(f"{os.getpid()} {p.pid}\n")
for line in p.stdout:
    append(f"{D}/kmsg.log", line)
