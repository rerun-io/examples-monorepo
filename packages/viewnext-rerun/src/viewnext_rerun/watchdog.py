"""Stop the viewnext-rerun-app unit before host MemAvailable drops below floor."""

import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import tyro

APP_UNIT: str = "viewnext-rerun-app"
DEFAULT_FLOOR_MIB: int = 3072
SAMPLE_EVERY_S: int = 60


def meminfo_kib(meminfo: str, name: str) -> int:
    """The kB value of the `name` line of /proc/meminfo text."""
    for line in meminfo.splitlines():
        if line.startswith(f"{name}:"):
            return int(line.split()[1])
    raise ValueError(f"no {name} line in /proc/meminfo")


def mem_available_mib(meminfo: str) -> int:
    return meminfo_kib(meminfo, "MemAvailable") // 1024


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def app_is_active() -> bool:
    return subprocess.run(["systemctl", "--user", "-q", "is-active", APP_UNIT], check=False).returncode == 0


def kill_app() -> None:
    subprocess.run(["systemctl", "--user", "kill", "-s", "KILL", APP_UNIT], check=False)


def file_logger(path: Path) -> Callable[[str], None]:
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(line: str) -> None:
        with path.open("a") as h:
            h.write(f"{line}\n")

    return log


@dataclass(slots=True)
class Watchdog:
    floor_mib: int
    is_active: Callable[[], bool]
    kill: Callable[[], None]
    log: Callable[[str], None]
    now: Callable[[], str] = now_iso

    def tick(self, second: int, available_mib: int) -> None:
        if available_mib < self.floor_mib and self.is_active():
            self.log(f"{self.now()} MemAvailable {available_mib} MiB < {self.floor_mib} MiB: stopping {APP_UNIT}")
            self.kill()
        if second % SAMPLE_EVERY_S == 0:
            self.log(f"{self.now()} MemAvailable {available_mib} MiB")


def watch(floor_mib: int = int(os.environ.get("VIEWNEXT_FLOOR_MIB", DEFAULT_FLOOR_MIB)), log: Path = Path("logs/watchdog.log")) -> None:
    wd = Watchdog(floor_mib=floor_mib, is_active=app_is_active, kill=kill_app, log=file_logger(log))
    second: int = 0
    while True:
        wd.tick(second, mem_available_mib(Path("/proc/meminfo").read_text()))
        second += 1
        time.sleep(1)


def main() -> None:
    tyro.cli(watch, description=__doc__)


if __name__ == "__main__":
    main()
