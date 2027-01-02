"""How much memory this process may still take on the host, and a refusal with a message instead of a kill by the kernel."""

from pathlib import Path

SPARE_BYTES: int = 8_000_000_000
"""Host memory a training leaves free: for the rest of the run, and for the machine's other jobs."""


class HostMemoryError(RuntimeError):
    """The host has too little free memory for what comes next."""


def available_bytes(meminfo: Path = Path("/proc/meminfo"), cgroup_root: Path = Path("/sys/fs/cgroup"), own_cgroup: Path = Path("/proc/self/cgroup")) -> int:
    """Memory this process can take: the machine's ``MemAvailable``, or less under a cgroup limit (a systemd unit's
    ``MemoryMax``). File cache counts as free in both: the kernel gives it back."""
    kib: int = next(int(line.split()[1]) for line in meminfo.read_text().splitlines() if line.startswith("MemAvailable:"))
    available: int = kib * 1024
    group: Path = cgroup_root / own_cgroup.read_text().strip().rpartition("::/")[2]
    while group != cgroup_root:
        limit: str = (group / "memory.max").read_text().strip() if (group / "memory.max").is_file() else "max"
        if limit != "max":
            stat: dict[str, int] = {name: int(value) for name, value in (line.split() for line in (group / "memory.stat").read_text().splitlines())}
            used: int = int((group / "memory.current").read_text()) - stat["inactive_file"] - stat["active_file"]
            available = min(available, int(limit) - used)
        group = group.parent
    return available


def require_host_memory(needed: int, what: str) -> None:
    """Raise unless ``needed`` bytes for ``what`` leave :data:`SPARE_BYTES` free.

    Raises:
        HostMemoryError: With both numbers.
    """
    available: int = available_bytes()
    if needed > 0 and available < needed + SPARE_BYTES:
        raise HostMemoryError(f"{what} needs {needed / 1e9:.0f} GB of RAM and {SPARE_BYTES / 1e9:.0f} GB to spare, but only {available / 1e9:.0f} GB are free")
