"""Fetch new live runs from the iPad into ``--into`` and print their numbers.

Runs from dl-server: the iPad is paired with the Mac mini, so the Mac copies each run folder out of SlamViewer's container
(``devicectl``) and streams it here. A run is a dataforge segment (one ``.rrd`` per layer) plus ``log.txt``; the numbers
come from the ``slam_rs`` layer's recording property ``slam_rs`` (crates/slam-rs-ios/src/live_run.rs).

    pixi run -e slam-rs-dev --frozen python packages/slam-rs/apple/host/pull_runs.py
"""

import io
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import tyro
from rerun.chunk import RrdReader

LAYERS: tuple[str, ...] = ("base", "video_wide", "sensor_metadata", "trail", "slam_rs")
COLUMNS: tuple[str, ...] = ("tracked", "processed", "fps", "track_ms_p50", "track_ms_p95", "dropped_busy", "ate_se3_m", "sim3_scale", "seconds")


@dataclass(frozen=True, slots=True)
class Config:
    into: Path = Path("/home/pablo/data/ipad-slam/runs/live")
    """Local folder; each run lands in ``<into>/<sequence>/``."""
    mac: str = "mac-mini"
    """ssh host the iPad is paired with."""
    device: str = "00008160-001E28D011400036"
    """The iPad's UDID."""
    bundle: str = "com.emve.SlamViewer"
    all_runs: bool = False
    """Fetch runs that already exist locally again."""


def mac(config: Config, command: str) -> bytes:
    return subprocess.run(["ssh", config.mac, command], check=True, capture_output=True).stdout


def device_runs(config: Config) -> list[str]:
    """The run folders in the app's Documents/runs (live runs only)."""
    listing = mac(
        config,
        f"xcrun devicectl device info files --device {config.device} --domain-type appDataContainer "
        f"--domain-identifier {config.bundle} --subdirectory Documents/runs",
    ).decode()
    names = {line.split()[0].split("/")[0] for line in listing.splitlines() if line.startswith("live-")}
    return sorted(names)


def fetch(config: Config, run: str) -> Path:
    """Copy one run folder to a temporary folder on the Mac (devicectl refuses paths with spaces), then tar it here."""
    tmp = f"/tmp/slamviewer-pull/{run}"
    script = (
        f"rm -rf {tmp} && mkdir -p /tmp/slamviewer-pull && xcrun devicectl device copy from --device {config.device} "
        f"--domain-type appDataContainer --domain-identifier {config.bundle} --source Documents/runs/{run} --destination {tmp} "
        f">/dev/null 2>&1 && COPYFILE_DISABLE=1 tar cf - -C /tmp/slamviewer-pull {run} && rm -rf {tmp}"
    )
    with tarfile.open(fileobj=io.BytesIO(mac(config, script))) as archive:
        archive.extractall(config.into, filter="data")
    return config.into / run


def numbers(run_dir: Path) -> dict[str, object]:
    """The ``slam_rs`` recording property of a run's result layer (empty when the run never finished)."""
    path = run_dir / "slam_rs.rrd"
    if not path.exists():
        return {}
    found: dict[str, object] = {}
    for chunk in RrdReader(str(path)).stream().to_chunks():
        if chunk.entity_path != "/__properties/slam_rs":
            continue
        batch: pa.RecordBatch = chunk.to_record_batch()
        for name in batch.schema.names:
            key = name.split(":")[-1]
            if key in COLUMNS:
                value = batch.column(name)[0].as_py()
                found[key] = value[0] if isinstance(value, list) else value
    return found


def megabytes(run_dir: Path) -> str:
    sizes = {layer: (run_dir / f"{layer}.rrd").stat().st_size / 1e6 for layer in LAYERS if (run_dir / f"{layer}.rrd").exists()}
    return " ".join(f"{layer}={size:.1f}" for layer, size in sizes.items())


def main(config: Config) -> None:
    config.into.mkdir(parents=True, exist_ok=True)
    for run in device_runs(config):
        if (config.into / run).exists() and not config.all_runs:
            continue
        fetch(config, run)
        print(f"fetched {run}")
    print(f"{'run':28s} " + " ".join(f"{c:>12s}" for c in COLUMNS) + "  sizes (MB)")
    for run_dir in sorted(p for p in config.into.iterdir() if p.is_dir() and p.name.startswith("live-")):
        n = numbers(run_dir)
        cells = " ".join(f"{n[c]:>12.3f}" if isinstance(n.get(c), float) else f"{str(n.get(c, '-')):>12s}" for c in COLUMNS)
        print(f"{run_dir.name:28s} {cells}  {megabytes(run_dir)}")


if __name__ == "__main__":
    main(tyro.cli(Config))
