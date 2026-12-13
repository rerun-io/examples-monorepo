"""Score all published poses, including poses after a restart."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
import tyro
from jaxtyping import Float64, Int64
from serde import serde
from serde.json import from_json, to_json

Points: TypeAlias = Float64[np.ndarray, "n 3"]
Times: TypeAlias = Int64[np.ndarray, "n"]


def excessive_speed(t: Times, p: Points) -> bool:
    """Check every eligible pair. Beyond the bounding box diagonal even the longest displacement is safe."""
    end: int = int(np.linalg.norm(np.ptp(p, axis=0)) * 2e8) + 1
    for gap in range(1, len(t)):
        dt: Times = t[gap:] - t[:-gap]
        if dt.min() > end:
            break
        if np.any((dt >= 50_000_000) & (np.linalg.norm(p[gap:] - p[:-gap], axis=1) > dt * 5e-9)):
            return True
    return False


def fit(p: Points, q: Points) -> tuple[Float64[np.ndarray, "n"], float]:
    """Return SE(3) residual norms and absolute Sim(3) scale error."""
    x: Points = p - p.mean(0)
    y: Points = q - q.mean(0)
    u, d, v = np.linalg.svd(x.T @ y)
    sign = np.array([1.0, 1.0, np.linalg.det(u @ v)])
    return np.linalg.norm(x @ (u * sign) @ v - y, axis=1), abs(1 - float(d @ sign / (x * x).sum()))


@dataclass(frozen=True, slots=True)
class Config:
    bin: Path
    gate: str
    out: Path
    backend: str = "cpu"
    jobs: int = 1
    clips: Path = Path(".")
    traj: Path = Path(".")
    config: Path = Path("configs/mono_phone_config.json")
    noise: float = 0.5
    cuts: str = "0"
    set: str = "tuning"
    rrd: Path | None = None
    gt: Path | None = None
    window: float = 1.0
    cut_len: int = 30
    cut_every: int = 10
    euroc: Path | None = None
    euroc_gt: Path | None = None
    arkit: Path | None = None
    cpu: Path | None = None
    r2: Path | None = None


@serde
@dataclass(frozen=True, slots=True)
class Clip:
    segment_id: str
    resolution_wh: list[list[int]]
    frame_t_ns: list[int]
    num_cameras: int
    framesets: int
    uptime_epoch_seconds: float = 0.0


@serde
@dataclass(frozen=True, slots=True)
class Summary:
    wall_s: float
    resets: list[dict] | None = None


@serde
@dataclass(frozen=True, slots=True)
class Score:
    name: str
    frames: int
    wall: float
    rss_kb: int
    tracked: float
    resets: int
    tti: float | None = None
    motion: float | None = None
    ate: float | None = None
    scale: float | None = None
    early: float | None = None
    diverged: bool = True


def score(name: str, clip: Clip, folder: Path, tr: Times, pr: Points, span: int, r2: bool = False) -> Score:
    rows = np.loadtxt(folder / "poses.csv", delimiter=",", skiprows=1, ndmin=2)
    if r2:
        resets = (folder / "log").read_text().count("watchdog restart")
        wall = float(rows[:, 9].sum() / 1000)
        rows = rows[rows[:, 1] == 1][:, [0, 2, 3, 4]]
    else:
        summary = from_json(Summary, (folder / "summary.json").read_text())
        resets = len(summary.resets or [])
        wall = summary.wall_s
    rss = int((folder / "rss").read_text()) if (folder / "rss").exists() else 0
    base = Score(name, clip.framesets, wall, rss, 100 * len(rows) / clip.framesets, resets)
    if len(rows) < 3:
        return base
    t = rows[:, 0].astype(np.int64)
    p = rows[:, 1:4]
    idx = np.searchsorted(tr, t).clip(1, len(tr) - 1)
    if span == 10:
        idx -= abs(tr[idx - 1] - t) < abs(tr[idx] - t)
        good = abs(tr[idx] - t) <= 5_000_000
        q = pr[idx]
    else:
        good = (tr[idx - 1] <= t) & (t <= tr[idx]) & (tr[idx] - tr[idx - 1] <= 80_000_000)
        q = np.column_stack([np.interp(t, tr, x) for x in pr.T])
    start = clip.frame_t_ns[0]
    j = np.searchsorted(tr, tr + 500_000_000)
    moving = (tr >= start) & (j < len(tr))
    j = j.clip(max=len(tr) - 1)
    moving &= np.linalg.norm(pr[j] - pr, axis=1) > (tr[j] - tr) * 5e-11
    motion = tr[moving][0] if moving.any() else start
    early = good & (t <= t[0] + span * 10**9)
    error, scale = fit(p[good], q[good])
    return Score(
        name,
        clip.framesets,
        wall,
        rss,
        base.tracked,
        resets,
        float(t[0] - start) / 1e9,
        float(t[0] - motion) / 1e9,
        float(np.sqrt(np.mean(error**2))),
        scale,
        fit(p[early], q[early])[1] if early.sum() >= 3 else None,
        bool(error.max() > 1 or excessive_speed(t, p)),
    )


TEST = "43896362 41126458 44358270 47204303 47115401 44796411 47332592 47332177 47895547 41254632".split()
TUNING = ["47204664", "41159762"]


def replay(c: Config, folder: Path, config: Path, clip: Clip, stream, legacy: bool = False, camera: int | None = None) -> None:
    (folder / "clip.json").write_text(to_json(clip))
    args = [
        str(c.bin),
        "replay",
        "--clip",
        str(folder),
        "--frames",
        "-",
        "--stream-frames",
        "--config",
        str(config),
        "--backend",
        c.backend,
        "--threads",
        "1",
        "--no-gba",
        "--out",
        str(folder / "poses.csv"),
        "--summary",
        str(folder / "summary.json"),
    ]
    if camera is not None:
        args.extend(["--out-camera", str(camera)])
    if legacy:
        root = c.clips.parents[1]
        args = [
            str(c.r2),
            str(root / "mono_msdmg_config.json"),
            str(root / "mono-phone-web.json"),
            str(folder / "calib.json"),
            str(folder / "imu.csv"),
            str(folder / "clip.json"),
            "/dev/stdin",
            str(clip.framesets),
            "1",
            "1",
            str(clip.framesets),
            str(folder / "poses.csv"),
        ]
    if sys.platform == "linux":
        args = ["/usr/bin/time", "-f", "%M", "-o", str(folder / "rss"), *args]
    with (folder / "log").open("w") as log:
        subprocess.run(args, stdin=stream, stdout=log, stderr=log, check=True)


def phone(c: Config, key: str, offset: int, legacy: bool = False) -> Score:
    src = c.clips / key
    name = f"{key}_{offset}"
    folder = c.out / (("r2_" if legacy else "") + name)
    folder.mkdir(parents=True, exist_ok=True)
    orig = from_json(Clip, (src / "clip.json").read_text())
    t = orig.frame_t_ns
    first = int(np.searchsorted(t, t[0] + offset * 10**9))
    clip = Clip(orig.segment_id, orig.resolution_wh, t[first:], 1, len(t) - first, orig.uptime_epoch_seconds)
    lines = (src / "imu.csv").read_text().splitlines()
    keep = [row for row in lines[1:] if row and not row.startswith("#") and int(row.split(",")[0]) >= t[first] - 10000000]
    (folder / "imu.csv").write_text("\n".join([lines[0], *keep]) + "\n")
    import orjson

    cal = orjson.loads((src / "calib.json").read_bytes())
    for field in ("gyro_noise_std", "accel_noise_std", "gyro_bias_std", "accel_bias_std"):
        cal["value0"][field] = [v * c.noise for v in cal["value0"][field]]
    (folder / "calib.json").write_bytes(orjson.dumps(cal))
    skip = first * int(np.prod(orig.resolution_wh[0]))
    with subprocess.Popen(["tail", "-c", f"+{skip + 1}", src / "frames.u8"], stdout=subprocess.PIPE) as tail:
        try:
            # ARKit records the camera centre. The two legacy binaries assume coincident origins.
            replay(c, folder, c.config, clip, tail.stdout, legacy, camera=0 if c.r2 is None else None)
        finally:
            tail.stdout.close()
    tr, pr = reference(c.traj / f"{key}.traj", clip.uptime_epoch_seconds)
    return score(name, clip, folder, np.rint(tr * 1e9).astype(np.int64), pr, 10, legacy)


def reference(traj: Path, epoch_s: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.loadtxt(traj)
    rv = a[:, 1:4]
    # world_from_camera position = -R_cw^T t_cw; R_cw from the rotation vector (Rodrigues).
    p = np.empty((len(a), 3))
    for i in range(len(a)):
        th = np.linalg.norm(rv[i])
        k = rv[i] / th if th > 0 else np.zeros(3)
        kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        r_cw = np.eye(3) + np.sin(th) * kx + (1 - np.cos(th)) * kx @ kx
        p[i] = -r_cw.T @ a[i, 4:7]
    return a[:, 0] - epoch_s, p


def metrics(rows: list[Score]) -> dict[str, float]:
    def percentile(field: str, q: int = 50) -> float:
        values = [getattr(r, field) for r in rows if getattr(r, field) is not None]
        return float(np.percentile(values, q)) if values else -1.0

    return dict(
        runs=len(rows),
        init=sum(r.tti is not None for r in rows),
        tti=percentile("tti"),
        p90=percentile("tti", 90),
        maximum=percentile("tti", 100),
        motion=percentile("motion"),
        motion90=percentile("motion", 90),
        tracked=float(np.mean([r.tracked for r in rows])),
        diverged=sum(r.diverged for r in rows),
        restart=sum(r.resets > 0 for r in rows),
        ate=percentile("ate"),
        mean=sum(r.ate or 0 for r in rows) / len(rows),
        worst=percentile("ate", 100),
        scale=percentile("scale"),
        max_scale=percentile("scale", 100),
        early=percentile("early"),
        p75=percentile("early", 75),
        fps=sum(r.frames for r in rows) / sum(r.wall for r in rows),
        rss=max((r.rss_kb for r in rows if r.name == "41254632_0"), default=0),
    )


def gate(c: Config, name: str, m: dict, limits: dict, baseline: dict) -> None:
    import orjson

    passed = all(lo <= m[k] <= hi for k, (lo, hi) in limits.items())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    data = {"gate": name, "pass": passed, "numbers": m, "thresholds": limits, "baseline": baseline, "inputs": sys.argv, "commit": commit}
    (c.out / f"{name}.json").write_bytes(orjson.dumps(data, option=orjson.OPT_INDENT_2))
    print(name, "PASS" if passed else "FAIL", m, flush=True)


def phones(c: Config) -> list[Score]:
    keys = {"test": TEST, "tuning": TUNING, "all": TEST + TUNING}[c.set]
    jobs = [(key, int(offset)) for key in keys for offset in c.cuts.split(",")]
    with ThreadPoolExecutor(c.jobs) as pool:
        rows = list(pool.map(lambda pair: phone(c, *pair), jobs))
        (c.out / "scores.json").write_text(to_json(rows))
        m = metrics(rows)
        if c.gate == "G0":
            legacy = list(pool.map(lambda pair: phone(c, *pair, legacy=True), jobs))
            (c.out / "r2.json").write_text(to_json(legacy))
            gate(c, "G0", dict(bootstrap=m, r2=metrics(legacy), test=metrics(rows[::3][:10]), r2_test=metrics(legacy[::3][:10])), {}, {})
        if c.gate == "all" or "G2" in c.gate:
            gate(c, "G2", m, dict(init=(36, 36), tti=(0, 1.2), p90=(0, 3), maximum=(0, 5)), dict(x1=[1.02, 2.73, 4.47]))
        if c.gate == "all" or "G3" in c.gate:
            m["test_restarts"] = sum(r.resets > 0 for r in rows if r.name.split("_")[0] in TEST and r.name.endswith("_0"))
            gate(c, "G3", m, dict(runs=(36, 36), tracked=(95, 100), diverged=(0, 1), test_restarts=(0, 2)), dict(x1=[97.3, 7], r2=8))
        if c.gate == "all" or "G5" in c.gate:
            gate(c, "G5", m, dict(init=(36, 36), early=(0, 0.06), p75=(0, 0.10)), dict(x1=0.094))
        if "G4" in c.gate or c.gate == "all":
            whole = metrics([r for r in rows if r.name in {f"{key}_0" for key in TEST}])
            gate(
                c,
                "G4",
                whole,
                dict(init=(10, 10), ate=(0, 0.12), mean=(0, 0.2), worst=(0, 0.5), scale=(0, 0.05), max_scale=(0, 0.15)),
                dict(r2=[0.141, 0.251, 0.973]),
            )
        if "G8" in c.gate:
            gate(c, "G8", m, dict(rss=(1, 300 * 1024)), dict(r2_gb=4.36))
        if "G7" in c.gate:
            if c.backend == "cpu":
                gate(c, "G7a", m, dict(runs=(10, 10), fps=(140, 1e9)), dict(r2=129))
            else:
                cpu = from_json(list[Score], ((c.cpu or c.out.parent / "test-cpu") / "scores.json").read_text())
                m["gap"] = abs(m["tracked"] - metrics(cpu)["tracked"])
                gate(c, "G7b", m, dict(runs=(10, 10), fps=(140, 1e9), gap=(0, 2)), {})
    return rows


def segment(c: Config, path: Path, gt: Path, stereo: bool = False) -> list[Score]:
    from tempfile import TemporaryFile

    import orjson

    from slam_rs import _core
    from slam_rs.catalog_feed import LocalSegment, dataset_rig, open_segment
    from slam_rs.config import load_slam_config
    from slam_rs.reference import load_benchmarks, resolved_flow_config

    settings = load_slam_config()
    listed = load_benchmarks(settings).by_id(path.stem)
    config, _ = resolved_flow_config(settings, listed, profile="fast")
    config = config.with_backend("off")
    text = orjson.loads(config.to_json())
    if not stereo:
        text["value0"].update(
            {
                "config.vio_bootstrap": "inertial",
                "config.vio_bootstrap_window_s": c.window,
                "config.vio_bootstrap_grow_s": c.window + 0.5,
                "config.vio_bootstrap_slide_s": 0.25,
            }
        )
    results: list[Score] = []
    with open_segment(LocalSegment(path, gt, None), profile=dataset_rig(settings.dataset(listed.dataset_name)), decode_device="cpu") as feed:
        cameras = feed.cameras if stereo else feed.cameras[:1]
        calib = _core.Calibration.from_catalog(cameras, feed.imu).to_json()
        first, last = int(feed.frame_t_ns[0]), int(feed.frame_t_ns[-1])
        usable = (last - first) / 1e9 - c.cut_len
        starts = np.arange(0.0, usable + 1e-9, c.cut_every)
        if len(starts) < 4:
            starts = np.linspace(0.0, usable, 4) if usable > 0 else [0.0]
        for offset in [0.0] if c.euroc else starts:
            start = first + int(offset * 1e9)
            stop = last if c.euroc else min(last, start + c.cut_len * 10**9)
            name = f"{path.stem}_{offset:g}" + ("_stereo" if stereo else "")
            folder = c.out / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "calib.json").write_text(calib)
            (folder / "config.json").write_bytes(orjson.dumps(text))
            times: list[int] = []
            lines: list[str] = ["#t_ns,gx,gy,gz,ax,ay,az"]
            with TemporaryFile(dir=folder) as stream:
                for frame in feed.framesets(stop, start):
                    if frame.t_ns > stop:
                        break
                    times.append(int(frame.t_ns))
                    for image in frame.images[: len(cameras)]:
                        stream.write(image.tobytes())
                    imu = frame.imu
                    for t, g, a in zip(imu.t_ns.tolist(), imu.gyro_rad_s.tolist(), imu.accel_m_s2.tolist(), strict=True):
                        lines.append(",".join(map(str, [t, *g, *a])))
                (folder / "imu.csv").write_text("\n".join(lines) + "\n")
                stream.seek(0)
                clip = Clip(path.stem, [[cam.width, cam.height] for cam in cameras], times, len(cameras), len(times))
                replay(c, folder, folder / "config.json", clip, stream)
            ref = feed.ground_truth_between(start - 10**9, stop + 10**9)
            results.append(score(name, clip, folder, ref.t_ns, ref.position_m, 3))
            (folder / "score.json").write_text(to_json(results[-1]))
    return results


def main(c: Config) -> None:
    from dataclasses import replace

    if c.rrd and c.gt:
        with ThreadPoolExecutor(c.jobs) as pool:
            groups = pool.map(lambda p: segment(c, p, c.gt / p.name), sorted(c.rrd.glob("*.rrd")))
            rows = [r for group in groups for r in group]
        (c.out / "scores.json").write_text(to_json(rows))
        limits = dict(runs=(178, 178), diverged=(0, 0))
        if c.window == 1:
            limits.update(init=(178, 178), motion=(-100, 1.1), motion90=(-100, 1.5), early=(0, 0.03), ate=(0, 0.05))
        gate(
            c,
            "G6" if c.window == 1 else "G6b",
            metrics(rows),
            limits,
            dict(motion=1.0, motion90=1.24, early=0.021, ate=0.044, diverged=int(c.window == 0.5)),
        )
    elif c.euroc and c.euroc_gt and c.arkit:
        m = metrics(segment(c, c.euroc, c.euroc_gt))
        if c.backend == "gpu":
            m["stereo"] = metrics(segment(c, c.euroc, c.euroc_gt, True))["tracked"]
            gate(c, "G10", m, dict(tracked=(95, 100), stereo=(95, 100)), dict(frame=0))
        else:
            rows = phones(replace(c, clips=c.arkit, traj=c.arkit))
            cpu = from_json(list[Score], (c.cpu / "scores.json").read_text())
            limits = dict(motion=(-100, 1.5), tracked=(95, 100), ate=(0, 0.08), fps=(250, 1e9))
            for r in rows:
                m[r.name] = r.ate
                m[r.name + "_tracked"] = r.tracked
                limits[r.name] = (0, next(s.ate for s in cpu if s.name == r.name) * 1.1)
                limits[r.name + "_tracked"] = (95, 100)
            gate(c, "G9", m, limits, dict(fps=290, ate=0.060, tracked=95.5))
    else:
        phones(c)


if __name__ == "__main__":
    main(tyro.cli(Config))
