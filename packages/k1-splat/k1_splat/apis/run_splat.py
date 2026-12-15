"""Run the Rust dataset CLI and validate an optional run history."""

import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path

from serde import serde

from k1_splat.config import load_runs


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class Config:
    """Invoke k1-splat with a prepared dataset directory."""

    dataset: Path
    """Directory containing manifest.json."""
    binary: Path = Path("k1-splat")
    """Rust executable on PATH or an absolute path."""
    command: str = "inspect"
    """Subcommand supported by the selected binary."""
    extra_args: str = ""
    """Additional quoted Rust options, passed without a shell."""
    report: Path | None = None
    """Optional runs.json array to validate after a successful command."""


def main(config: Config) -> None:
    """Stream native output and propagate command or validation failures."""
    args: list[str] = [str(config.binary), config.command, "--dataset", str(config.dataset), *shlex.split(config.extra_args)]
    print(shlex.join(args), flush=True)
    subprocess.run(args, check=True)
    if config.report is not None:
        for run in load_runs(config.report):
            print(f"{run.machine} {run.input} @ {run.commit} | {run.gaussians} Gaussians | {run.train_ms_per_step:g} ms/step | {run.map_fps:g} fps")
