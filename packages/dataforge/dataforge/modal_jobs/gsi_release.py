"""The Modal side of ``dataforge-gsi-release`` (``dataforge.apis.gsi_release``): the worker image, the warm worker class, and
the launch.

Image: the repository at the launched commit (``git archive``, so the image is that commit and nothing else), ``pixi install
--frozen -e dataforge-modal`` with pixi ``PIXI_VERSION`` (the lock's version; newer ones refuse its ``__cuda_arch``), the somafit
extension built in place, and the environment's ``bin`` first on ``PATH`` (Modal needs ``python`` and ``pip`` there). The fit's
private assets (somafit's tables, the MANO pickles) are on the Modal Volume ``ASSETS_VOLUME``; the bucket's keys are a per-run
secret from the launcher's environment (``bucket_secret``). Neither is in the image.

Worker: ``UnitWorker`` keeps one ``UnitRunner`` per container for up to ``UNITS_PER_CONTAINER`` units; each unit runs on
fresh convert and fit processes (``UnitRunner``), forked from the container's forkserver.
"""

import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import modal  # pyrefly: ignore[missing-import]  # only in the dataforge-modal and dataforge-soma-x-dev environments

from dataforge.apis.gsi_release import COMMIT_ENVIRONMENT, Config, UnitRunner, UnitSummary, WorkerConfig, worker_run_start
from dataforge.gsi.bucket import ENVIRONMENT
from dataforge.gsi.release import Unit

APP_NAME: str = "dataforge-gsi-release"
PIXI_VERSION: str = "0.83.0"
PIXI_ENVIRONMENT: str = "dataforge-modal"
REPO: Path = Path(__file__).resolve().parents[4]
IMAGE_REPO: str = "/repo"
ASSETS_VOLUME: str = "dataforge-gsi-release-assets"
ASSETS: str = "/assets"
TABLES: str = f"{ASSETS}/somafit_tables.safetensors"
GPU: str = "L4"
CPU: float = 14.0
"""Cores beside the L4: SOMA-X is CPU-bound, and convert takes ~0.3 core-s per episode."""
MEMORY_MB: int = 40960
TIMEOUT_S: int = 1800
"""A unit is ~1 minute; 30 minutes cover the largest episodes and a slow bucket."""
RETRIES: modal.Retries = modal.Retries(max_retries=2, initial_delay=10.0, backoff_coefficient=2.0)
UNITS_PER_CONTAINER: int = 4
"""Units a container takes before Modal replaces it: a bound on anything a process keeps across units (``UnitRunner`` already
starts fresh worker processes per unit for rerun-sdk's thread leak)."""


def release_image(commit: str) -> modal.Image:
    """The worker image of ``commit`` (see the module docstring). The launcher writes the commit's archive; a worker, which
    rebuilds this object when it imports the module, finds the image built already."""
    archive: Path = Path(tempfile.gettempdir()) / f"dataforge-gsi-release-{commit}.tar"
    if modal.is_local() and not archive.is_file():
        subprocess.run(["git", "-C", str(REPO), "archive", "--output", str(archive), commit], check=True)
    environment_bin: str = f"{IMAGE_REPO}/.pixi/envs/{PIXI_ENVIRONMENT}/bin"
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("curl", "ca-certificates")
        .run_commands(
            f"curl -fsSL -o /usr/local/bin/pixi https://github.com/prefix-dev/pixi/releases/download/v{PIXI_VERSION}/pixi-x86_64-unknown-linux-musl",
            "chmod +x /usr/local/bin/pixi",
        )
        .add_local_file(archive, "/tmp/repo.tar", copy=True)
        .run_commands(
            f"mkdir -p {IMAGE_REPO} && tar -xf /tmp/repo.tar -C {IMAGE_REPO} && rm /tmp/repo.tar",
            f"cd {IMAGE_REPO} && CONDA_OVERRIDE_CUDA=13.0 pixi install --frozen -e {PIXI_ENVIRONMENT}",
        )
        # Mojo takes its GPU target from the device it finds: without one the build stops ("target 'unknown'").
        .run_commands(f"cd {IMAGE_REPO} && pixi run --frozen -e {PIXI_ENVIRONMENT} _somafit-build", gpu=GPU)
        .env(
            {
                "PATH": f"{environment_bin}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                "PIXI_ENVIRONMENT_NAME": PIXI_ENVIRONMENT,
                COMMIT_ENVIRONMENT: commit,
                "SOMAFIT_TABLES": TABLES,
                "HF_HUB_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
                # rerun-sdk's query runtime starts a thread per core in every process; 16 processes on a large host add up.
                "TOKIO_WORKER_THREADS": "4",
                "RERUN_ANALYTICS": "0",
            }
        )
    )


COMMIT: str = os.environ.get(COMMIT_ENVIRONMENT, "")
"""The launched commit: set by ``dataforge.apis.gsi_release.main`` before it imports this module, baked into the image on the
workers. Without one (a test that imports the module) the worker class has no image and ``launch_units`` refuses to start."""
app: modal.App = modal.App(APP_NAME)


def bucket_secret() -> modal.Secret:
    """The bucket's keys (``gsi.bucket.ENVIRONMENT``) from the launcher's environment, bound to this run only: nothing is stored on
    Modal and nothing is in the image. A worker, which rebuilds this object at import, gets them as environment variables."""
    if not (modal.is_local() and COMMIT):
        return modal.Secret.from_dict({})
    return modal.Secret.from_dict({name: os.environ[name] for name in ENVIRONMENT})


@app.cls(
    image=release_image(COMMIT) if COMMIT else None,
    gpu=GPU,
    cpu=CPU,
    memory=MEMORY_MB,
    timeout=TIMEOUT_S,
    retries=RETRIES,
    max_inputs=UNITS_PER_CONTAINER,
    volumes={ASSETS: modal.Volume.from_name(ASSETS_VOLUME)},
    secrets=[bucket_secret()],
    include_source=False,
)
class UnitWorker:
    """One warm container: its ``UnitRunner`` starts with the first unit's settings and serves every later unit."""

    @modal.enter()
    def place_assets(self) -> None:
        """The MANO pickles where simplecv looks for them (its package's ``data``); the runner starts with the first unit."""
        import simplecv

        self.runner: UnitRunner | None = None

        data: Path = Path(simplecv.__file__).resolve().parent / "data"
        data.mkdir(exist_ok=True)
        for side in ("LEFT", "RIGHT"):
            if not (data / f"MANO_{side}.pkl").is_file():
                shutil.copyfile(f"{ASSETS}/MANO_{side}.pkl", data / f"MANO_{side}.pkl")

    @modal.method()
    def run_unit(self, unit: Unit, config: WorkerConfig) -> UnitSummary:
        """Convert, fit and publish one unit, then commit its manifest."""
        if self.runner is None:
            from dataforge.gsi.bucket import BucketWriter, client_from_environment

            self.runner = UnitRunner(config, BucketWriter(client_from_environment(), config.bucket, config.root), worker_run_start(config))
        if asdict(self.runner.config) != asdict(config):
            raise RuntimeError("one container serves one launch's worker settings")
        return self.runner.run(unit)

    @modal.exit()
    def close(self) -> None:
        if self.runner is not None:
            self.runner.close()


def launch_units(config: Config, units: list[Unit], commit: str) -> None:
    """Start ``units`` on Modal, detached (the run goes on without this process); each unit's manifest lands in the bucket."""
    if commit != COMMIT:
        raise RuntimeError(f"this module was imported for commit {COMMIT!r}, not {commit}: set {COMMIT_ENVIRONMENT} before importing it")
    worker = UnitWorker.with_options(max_containers=config.max_containers, region=config.region)  # pyrefly: ignore[missing-attribute]
    with modal.enable_output(), app.run(detach=True):
        worker().run_unit.spawn_map(units, [config.worker] * len(units))
    print(f"started {len(units)} unit(s) on Modal app {APP_NAME} at {commit[:12]}; each commits {config.worker.root}/_run/units/unit_<n>.parquet")


def upload_assets() -> None:
    """Put the fit's private assets on ``ASSETS_VOLUME`` from this machine's copies (Hugging Face cache, simplecv's data)."""
    import simplecv

    from dataforge.soma_x_fit import soma_tables

    volume: modal.Volume = modal.Volume.from_name(ASSETS_VOLUME, create_if_missing=True)
    data: Path = Path(simplecv.__file__).resolve().parent / "data"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(soma_tables()), Path(TABLES).name)
        for side in ("LEFT", "RIGHT"):
            batch.put_file(str(data / f"MANO_{side}.pkl"), f"MANO_{side}.pkl")
    print(f"uploaded somafit's tables and the MANO pickles to the Modal volume {ASSETS_VOLUME}")
