"""Prepare replay inputs for replay_native from a replay bundle (no ground truth used here).

Usage:
  python -I prep.py frames <bundle_dir> <out_u8> <out_clip_json>
  python -I prep.py imu <bundle_dir> <out_csv> [--rate HZ] [--jitter-ms J] [--offset-ms O] [--seed S]
  python -I prep.py calib <calib_in_json> <out_json> [--fscale F]
"""
import argparse
import io
import json
from pathlib import Path

import numpy as np


def frames(bundle: Path, out_u8: Path, out_clip: Path) -> None:
    from PIL import Image

    index = json.loads((bundle / "index.json").read_text())
    blob = (bundle / "frames.bin").read_bytes()
    w = h = None
    with out_u8.open("wb") as f:
        for e in index:
            img = Image.open(io.BytesIO(blob[e["offset"] : e["offset"] + e["length"]])).convert("L")
            w, h = img.size
            f.write(np.asarray(img, dtype=np.uint8).tobytes())
    out_clip.write_text(json.dumps({"frame_t_ns": [e["t_ns"] for e in index], "resolution_wh": [[w, h]]}))
    print(f"{len(index)} frames {w}x{h}")


def imu(bundle: Path, out_csv: Path, rate: float, jitter_ms: float, offset_ms: float, seed: int, avg: bool = False) -> None:
    rows = np.asarray(json.loads((bundle / "imu.json").read_text())["rows"], dtype=np.float64)
    t = rows[:, 0].astype(np.int64)
    if rate > 0:
        # Phone-like sampling: one raw sample per 1/rate grid point (nearest), no averaging.
        grid = np.arange(t[0], t[-1], 1e9 / rate)
        idx = np.unique(np.clip(np.searchsorted(t, grid), 0, len(t) - 1))
        if avg:
            # Anti-aliased decimation (a phone's sensor hub filters before
            # delivering 60 Hz): mean of the raw samples in each output period.
            c = np.vstack([np.zeros((1, rows.shape[1])), np.cumsum(rows, axis=0)])
            lo = np.concatenate([[0], idx[:-1] + 1])
            hi = idx + 1
            vals = (c[hi] - c[lo]) / (hi - lo)[:, None]
            vals[:, 0] = rows[idx, 0]
            rows = vals
        rows, t = (rows, t[idx]) if avg else (rows[idx], t[idx])
    t = t.astype(np.float64)
    if jitter_ms > 0:
        rng = np.random.default_rng(seed)
        t = t + rng.uniform(-jitter_ms, jitter_ms, size=t.shape) * 1e6
    # Unknown camera-IMU offset: the IMU clock is shifted by offset_ms relative to the frames.
    t = t + offset_ms * 1e6
    order = np.argsort(t, kind="stable")
    t, rows = t[order].astype(np.int64), rows[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    with out_csv.open("w") as f:
        f.write("#t_ns,gyro_x,gyro_y,gyro_z,accel_x,accel_y,accel_z\n")
        for ti, r in zip(t[keep], rows[keep]):
            f.write(f"{ti}," + ",".join(repr(float(v)) for v in r[1:7]) + "\n")
    print(f"{keep.sum()} imu samples, mean rate {1e9 * (keep.sum() - 1) / (t[keep][-1] - t[keep][0]):.1f} Hz")


def calib(src: Path, out: Path, fscale: float, noise_scale: float = 1.0) -> None:
    d = json.loads(src.read_text())
    v = d["value0"]
    v["accel_noise_std"] = [a * noise_scale for a in v["accel_noise_std"]]
    v["gyro_noise_std"] = [g * noise_scale for g in v["gyro_noise_std"]]
    for c in d["value0"]["intrinsics"]:
        c["intrinsics"]["fx"] *= fscale
        c["intrinsics"]["fy"] *= fscale
    out.write_text(json.dumps(d))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("what")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("c", nargs="?")
    p.add_argument("--rate", type=float, default=0.0)
    p.add_argument("--jitter-ms", type=float, default=0.0)
    p.add_argument("--offset-ms", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fscale", type=float, default=1.0)
    p.add_argument("--avg", action="store_true")
    p.add_argument("--noise-scale", type=float, default=1.0)
    x = p.parse_args()
    if x.what == "frames":
        frames(Path(x.a), Path(x.b), Path(x.c))
    elif x.what == "imu":
        imu(Path(x.a), Path(x.b), x.rate, x.jitter_ms, x.offset_ms, x.seed, x.avg)
    else:
        calib(Path(x.a), Path(x.b), x.fscale, x.noise_scale)


if __name__ == "__main__":
    main()
