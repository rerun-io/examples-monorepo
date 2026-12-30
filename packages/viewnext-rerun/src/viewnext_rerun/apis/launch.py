"""Run the app as capped transient user units, share it on the tailnet, and stop it."""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import tyro

from viewnext_rerun.studio import DEFAULT_PORT
from viewnext_rerun.watchdog import APP_UNIT, DEFAULT_FLOOR_MIB, mem_available_mib

WATCHDOG_UNIT: str = "viewnext-rerun-watchdog"
TAILNET_UNIT: str = "viewnext-rerun-tailnet"
UNIT_GLOB: str = "viewnext-rerun-*"
FORWARDED_PREFIX: str = "VIEWNEXT_"
DEFAULT_MEMORY_MAX: str = "130G"
LAUNCHER_ONLY: frozenset[str] = frozenset({"VIEWNEXT_PORT", "VIEWNEXT_MEMORY_MAX", "VIEWNEXT_FLOOR_MIB"})


@dataclass(frozen=True, slots=True)
class Settings:
    project: Path
    port: int
    memory_max: str
    floor_mib: int
    forwarded: tuple[tuple[str, str], ...] = ()

    @property
    def data_dir(self) -> Path:
        pkg_data: Path = self.project / "packages" / "viewnext-rerun" / "data"
        return pkg_data if (self.project / "packages" / "viewnext-rerun").is_dir() else self.project

    @staticmethod
    def from_env(env: Mapping[str, str], project: Path) -> "Settings":
        return Settings(
            project=project,
            port=int(env.get("VIEWNEXT_PORT", str(DEFAULT_PORT))),
            memory_max=env.get("VIEWNEXT_MEMORY_MAX", DEFAULT_MEMORY_MAX),
            floor_mib=int(env.get("VIEWNEXT_FLOOR_MIB", str(DEFAULT_FLOOR_MIB))),
            forwarded=tuple(sorted((k, v) for k, v in env.items() if k.startswith(FORWARDED_PREFIX) and k not in LAUNCHER_ONLY)),
        )


@dataclass(frozen=True, slots=True)
class UnitState:
    name: str
    active: str
    sub: str


def watchdog_argv(python: str, settings: Settings) -> list[str]:
    return [
        "systemd-run", "--user", f"--unit={WATCHDOG_UNIT}", "-p", "MemoryMax=256M", "--collect",
        python, "-m", "viewnext_rerun.watchdog", "--floor-mib", str(settings.floor_mib), "--log", str(settings.data_dir / "logs" / "watchdog.log"),
    ]


def app_argv(pixi: str, settings: Settings) -> list[str]:
    forwarded = [a for k, v in settings.forwarded for a in ("-E", f"{k}={v}")]
    log_path: str = shlex.quote(str(settings.data_dir / "logs" / "app.log"))
    return [
        "systemd-run", "--user", f"--unit={APP_UNIT}", "-p", f"MemoryMax={settings.memory_max}", "-p", "MemorySwapMax=1G", "--collect",
        f"--working-directory={settings.project}", "-E", f"VIEWNEXT_PORT={settings.port}", *forwarded,
        "-E", "PYTORCH_ALLOC_CONF=expandable_segments:True",   # a 768p video fills the card; PyTorch's usual cache holds 2 GiB that do not fit the next block
        "-E", f"PATH={Path(pixi).parent}:/usr/bin:/bin",
        "/usr/bin/bash", "-c", f"exec {shlex.quote(pixi)} run -e viewnext-rerun --frozen viewnext-serve > {log_path} 2>&1",
    ]


def find_pixi(env: Mapping[str, str], which: Callable[[str], str | None]) -> str:
    if not (found := env.get("PIXI_EXE") or which("pixi")):
        raise RuntimeError("pixi not found: neither PIXI_EXE nor PATH names it")
    return found


def tailnet_unit(app_port: int, tailnet_port: int) -> str:
    return TAILNET_UNIT if tailnet_port == app_port else f"{TAILNET_UNIT}-{tailnet_port}"


def tailnet_argv(tailscale: str, unit: str, tailnet_port: int, app_port: int) -> list[str]:
    return ["systemd-run", "--user", f"--unit={unit}", "-p", "MemoryMax=256M", "--collect", tailscale, "serve", f"--https={tailnet_port}", f"http://127.0.0.1:{app_port}"]


def tailnet_port_taken(serve_status: str, listeners: str, port: int) -> bool:
    return re.search(rf":{port}( |$)", serve_status, re.MULTILINE) is not None or "tailscale0" in listeners


def dns_name(status_json: str) -> str:
    return json.loads(status_json)["Self"]["DNSName"].rstrip(".")


def studio_url(host: str, port: int) -> str:
    return f"https://{host}:{port}/studio/"


def parse_units(list_units: str) -> list[UnitState]:
    return [UnitState(f[0].removesuffix(".service"), f[2], f[3]) for line in list_units.splitlines() if len(f := line.split()) >= 4]


def tailnet_port_of(unit: str, app_port: int) -> int | None:
    if unit == TAILNET_UNIT:
        return app_port
    return int(m.group(1)) if (m := re.fullmatch(rf"{TAILNET_UNIT}-(\d+)", unit)) else None


def is_ours(unit: str) -> bool:
    return unit in (APP_UNIT, WATCHDOG_UNIT) or tailnet_port_of(unit, 0) is not None


def stop_argv(units: list[str]) -> list[str]:
    return ["systemctl", "--user", "stop", *sorted(units, key=lambda u: ({APP_UNIT: 1, WATCHDOG_UNIT: 2}.get(u, 0), u))]


def _output(argv: list[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, check=False).stdout


def _is_active(unit: str) -> bool:
    return subprocess.run(["systemctl", "--user", "-q", "is-active", unit], check=False).returncode == 0


def _listeners(port: int) -> str:
    return _output(["ss", "-ltnH", f"sport = :{port}"])


def _healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/studio/api/health", timeout=5) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _units() -> list[UnitState]:
    return [u for u in parse_units(_output(["systemctl", "--user", "list-units", "--all", "--plain", "--no-legend", UNIT_GLOB])) if is_ours(u.name)]


def _tailscale() -> str:
    if (found := shutil.which("tailscale")) is None:
        raise RuntimeError("tailscale not found on PATH")
    return found


@dataclass(frozen=True, slots=True)
class Start:
    wait: bool = False
    timeout_s: float = 600.0

    def run(self, settings: Settings) -> None:
        if _listeners(settings.port).strip():
            raise RuntimeError(f"port {settings.port} is in use")
        for folder in (settings.data_dir / "logs", settings.data_dir / "outputs"):
            folder.mkdir(parents=True, exist_ok=True)
        if not _is_active(WATCHDOG_UNIT):
            subprocess.run(watchdog_argv(sys.executable, settings), check=True)
            print(f"{WATCHDOG_UNIT} started")
        subprocess.run(app_argv(find_pixi(os.environ, shutil.which), settings), check=True)
        print(f"{APP_UNIT} starting on 127.0.0.1:{settings.port} (MemoryMax={settings.memory_max}); tail -f {settings.data_dir / 'logs' / 'app.log'}", flush=True)
        if self.wait:
            t0 = time.monotonic()
            while not _healthy(settings.port):
                if not _is_active(APP_UNIT):
                    raise RuntimeError(f"{APP_UNIT} stopped before it answered; see {settings.data_dir / 'logs' / 'app.log'}")
                if time.monotonic() - t0 > self.timeout_s:
                    raise RuntimeError(f"{APP_UNIT} did not answer on 127.0.0.1:{settings.port} within {self.timeout_s:.0f} s; see {settings.data_dir / 'logs' / 'app.log'}")
                time.sleep(5)
            print(f"{APP_UNIT} healthy after {time.monotonic() - t0:.0f} s: http://127.0.0.1:{settings.port}/studio/")


@dataclass(frozen=True, slots=True)
class Tailnet:
    port: int | None = None

    def run(self, settings: Settings) -> None:
        tp = self.port if self.port is not None else settings.port
        unit = tailnet_unit(settings.port, tp)
        if _is_active(unit):
            print(f"{unit} is already running")
            return
        if not _healthy(settings.port):
            raise RuntimeError(f"the app does not answer on 127.0.0.1:{settings.port} (start it with `pixi run -e viewnext-rerun viewnext-start --wait`)")
        ts = _tailscale()
        if tailnet_port_taken(_output([ts, "serve", "status"]), _listeners(tp), tp):
            raise RuntimeError(f"tailscale serve already uses port {tp}; pick another --port")
        subprocess.run(tailnet_argv(ts, unit, tp, settings.port), check=True)
        print(f"{unit} started: {studio_url(dns_name(_output([ts, 'status', '--json'])), tp)}")


@dataclass(frozen=True, slots=True)
class Stop:
    def run(self, settings: Settings) -> None:
        if not (names := [u.name for u in _units()]):
            print("no viewnext units")
            return
        subprocess.run(stop_argv(names), check=True)
        print(f"stopped {' '.join(names)}")


@dataclass(frozen=True, slots=True)
class Status:
    def run(self, settings: Settings) -> None:
        units = _units()
        for u in units:
            print(f"{u.name:<28} {u.active} ({u.sub})")
        if not units:
            print("no viewnext units")
        print(f"app 127.0.0.1:{settings.port}: {'healthy' if _healthy(settings.port) else 'not answering'}")
        if ports := [p for u in units if u.active == "active" and (p := tailnet_port_of(u.name, settings.port)) is not None]:
            host = dns_name(_output([_tailscale(), "status", "--json"]))
            for p in ports:
                print(f"tailnet: {studio_url(host, p)}")
        print(f"MemAvailable {mem_available_mib(Path('/proc/meminfo').read_text()) / 1024:.1f} GiB")


Command = Annotated[Start, tyro.conf.subcommand("start")] | Annotated[Tailnet, tyro.conf.subcommand("tailnet")] | Annotated[Stop, tyro.conf.subcommand("stop")] | Annotated[Status, tyro.conf.subcommand("status")]


def main() -> None:
    try:
        tyro.cli(Command, description=__doc__).run(Settings.from_env(os.environ, Path(os.environ.get("PIXI_PROJECT_ROOT") or Path.cwd())))
    except (RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
