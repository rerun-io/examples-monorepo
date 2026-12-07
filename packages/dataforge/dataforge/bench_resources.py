"""Resource samples over time for end-to-end benchmarks (``dataforge-e2e-bench``).

A background thread reads the host's counters every ``interval_s`` and appends one ``ResourceSample`` per tick to a JSONL
file: host CPU and memory, the benchmark's own process tree (CPU, RSS, thread states, bytes through read/write calls), the
NFS mount's wire traffic and round-trip latency (``/proc/self/mountstats``), one NIC, one block device, and the GPU (a
``nvidia-smi`` stream: SM, memory, NVENC and NVDEC). Host counters include every other process on the host; the tree
counters are the benchmark's alone. The NIC carries both the internet download and the NFS traffic: internet ≈ NIC
receive minus NFS read.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field, fields
from pathlib import Path

import psutil
from serde import serde
from serde.json import to_json

MB: float = 1e6
GB: float = 1e9


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class ResourceSample:
    """The host and the benchmark's process tree over one sampling interval (rates are per second over that interval)."""

    t_s: float
    """Seconds since the sampler started (end of the interval)."""
    stage: str
    """The stage running at the end of the interval ("" between stages)."""
    cpu_busy_pct: float
    """Host CPU busy, percent of all cores."""
    cpu_iowait_pct: float
    """Host CPU in iowait, percent of all cores."""
    load_1m: float
    """Host 1-minute load average."""
    mem_available_gb: float
    """Host memory available."""
    tree_cpu_cores: float
    """Cores the benchmark's child processes kept busy."""
    tree_rss_gb: float
    """Summed resident memory of the child processes."""
    tree_processes: int
    """Child processes alive."""
    tree_threads_running: int
    """Their threads in state R (running or runnable)."""
    tree_threads_disk_wait: int
    """Their threads in state D (uninterruptible: disk or NFS wait)."""
    tree_threads_sleeping: int
    """Their threads in state S (sleeping: locks, sockets, queues, idle pools)."""
    tree_read_mbs: float
    """Bytes the children read through read calls (files, NFS, sockets), MB/s."""
    tree_write_mbs: float
    """Bytes the children wrote through write calls, MB/s."""
    nfs_read_mbs: float
    """NFS READ payload received on the watched mount (whole host), MB/s."""
    nfs_write_mbs: float
    """NFS WRITE payload sent on the watched mount (whole host), MB/s."""
    nfs_read_ops: float
    """NFS READ calls per second."""
    nfs_write_ops: float
    """NFS WRITE calls per second."""
    nfs_read_rtt_ms: float | None
    """Mean round trip of the interval's NFS READs; null without any."""
    nfs_write_rtt_ms: float | None
    """Mean round trip of the interval's NFS WRITEs; null without any."""
    net_rx_mbs: float
    """NIC receive (internet and NFS), MB/s."""
    net_tx_mbs: float
    """NIC transmit, MB/s."""
    disk_read_mbs: float
    """Local block device reads, MB/s."""
    disk_write_mbs: float
    """Local block device writes, MB/s."""
    disk_util_pct: float
    """Local block device busy time, percent of the interval."""
    gpu_util_pct: float | None
    """GPU SM utilisation (nvidia-smi); null without a reading."""
    gpu_mem_gb: float | None
    """GPU memory in use (every process)."""
    nvenc_pct: float | None
    """NVENC utilisation."""
    nvdec_pct: float | None
    """NVDEC utilisation."""


SAMPLE_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(ResourceSample) if f.name not in ("t_s", "stage"))
"""The numeric fields of a sample."""
RATE_FIELDS: tuple[str, ...] = tuple(name for name in SAMPLE_FIELDS if name.endswith("_mbs"))
"""Fields in MB/s, which a stage summary also integrates into GB."""


@serde(deny_unknown_fields=True)
@dataclass(frozen=True, slots=True)
class StageResources:
    """One stage's samples, summarised."""

    samples: int
    """Samples taken while the stage ran."""
    mean: dict[str, float]
    """Mean of each numeric field over the stage's samples (fields without a reading left out)."""
    peak: dict[str, float]
    """Maximum of each numeric field."""
    total_gb: dict[str, float]
    """Each MB/s field integrated over the stage: GB moved."""


def summarise(samples: list[ResourceSample], interval_s: float) -> StageResources:
    """Mean, peak and integrated totals of a stage's samples (each sample stands for ``interval_s``)."""
    mean: dict[str, float] = {}
    peak: dict[str, float] = {}
    for name in SAMPLE_FIELDS:
        values: list[float] = [float(value) for sample in samples if (value := getattr(sample, name)) is not None]
        if values:
            mean[name] = sum(values) / len(values)
            peak[name] = max(values)
    total_gb: dict[str, float] = {name.removesuffix("_mbs"): sum(getattr(sample, name) for sample in samples) * interval_s * MB / GB for name in RATE_FIELDS}
    return StageResources(samples=len(samples), mean=mean, peak=peak, total_gb=total_gb)


@dataclass(slots=True)
class Counters:
    """Cumulative host counters at one instant."""

    at_s: float
    cpu_busy_s: float
    cpu_iowait_s: float
    cpu_total_s: float
    nfs_read: tuple[int, int, int]
    """READ: ops, payload bytes, cumulative round trip ms."""
    nfs_write: tuple[int, int, int]
    net: tuple[int, int]
    """NIC receive and transmit bytes."""
    disk: tuple[int, int, int]
    """Sectors read, sectors written, busy ms."""


def read_counters(mount: Path, nic: str, disk: str) -> Counters:
    """Read the host's cumulative counters: /proc/stat, /proc/self/mountstats, /proc/net/dev, /proc/diskstats."""
    cpu: list[int] = [int(value) for value in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    ticks: float = float(os.sysconf("SC_CLK_TCK"))
    idle: int = cpu[3] + cpu[4]  # idle + iowait
    nfs_read: tuple[int, int, int] = (0, 0, 0)
    nfs_write: tuple[int, int, int] = (0, 0, 0)
    in_mount: bool = False
    for line in Path("/proc/self/mountstats").read_text().splitlines():
        if line.startswith("device "):
            in_mount = f" mounted on {mount} with fstype nfs" in line
        elif in_mount and line.strip().startswith(("READ:", "WRITE:")):
            parts: list[str] = line.split()
            # ops trans timeouts bytes_sent bytes_recv queue rtt execute: READ's payload comes back, WRITE's goes out
            if parts[0] == "READ:":
                nfs_read = (int(parts[1]), int(parts[5]), int(parts[7]))
            else:
                nfs_write = (int(parts[1]), int(parts[4]), int(parts[7]))
    net: tuple[int, int] = (0, 0)
    for line in Path("/proc/net/dev").read_text().splitlines():
        name, _, values = line.partition(":")
        if name.strip() == nic:
            numbers: list[str] = values.split()
            net = (int(numbers[0]), int(numbers[8]))
    disk_counters: tuple[int, int, int] = (0, 0, 0)
    for line in Path("/proc/diskstats").read_text().splitlines():
        parts = line.split()
        if parts[2] == disk:
            disk_counters = (int(parts[5]), int(parts[9]), int(parts[12]))
    return Counters(
        at_s=time.perf_counter(),
        cpu_busy_s=(sum(cpu[:8]) - idle) / ticks,
        cpu_iowait_s=cpu[4] / ticks,
        cpu_total_s=sum(cpu[:8]) / ticks,
        nfs_read=nfs_read,
        nfs_write=nfs_write,
        net=net,
        disk=disk_counters,
    )


def no_gpu_reading() -> list[float | None]:
    """The GPU fields before the first nvidia-smi line (or without a GPU)."""
    return [None, None, None, None]


@dataclass
class ResourceSampler:
    """Samples the host and this process's children into ``output`` (JSONL) until ``stop()``; ``stage`` labels the samples."""

    output: Path
    """JSONL file, one ``ResourceSample`` per line."""
    interval_s: float = 0.5
    mount: Path = Path("/mnt/nas/ssd-8tb")
    nic: str = "enp11s0"
    disk: str = "nvme0n1"
    stage: str = ""
    samples: list[ResourceSample] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event)
    _thread: threading.Thread | None = None
    _gpu: list[float | None] = field(default_factory=no_gpu_reading)
    """Latest SM %, memory GB, NVENC %, NVDEC % from the nvidia-smi stream."""
    _smi: subprocess.Popen[str] | None = None

    def start(self) -> None:
        """Start the GPU stream and the sampling thread."""
        self.output.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._smi = subprocess.Popen(
                [
                    "nvidia-smi", "-i", "0", "--format=csv,noheader,nounits", f"-lms={int(self.interval_s * 1000)}",
                    "--query-gpu=utilization.gpu,memory.used,utilization.encoder,utilization.decoder",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
            )
            threading.Thread(target=self._read_gpu, daemon=True).start()
        except FileNotFoundError:
            self._smi = None  # no NVIDIA GPU: the GPU fields stay null
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop sampling; the file holds every sample."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._smi is not None:
            self._smi.terminate()
            self._smi.wait()

    def _read_gpu(self) -> None:
        assert self._smi is not None and self._smi.stdout is not None
        for line in self._smi.stdout:
            parts: list[str] = [part.strip() for part in line.split(",")]
            if len(parts) == 4:
                self._gpu = [float(parts[0]), float(parts[1]) / 1024.0, float(parts[2]), float(parts[3])]

    def _run(self) -> None:
        me: psutil.Process = psutil.Process()
        start_s: float = time.perf_counter()
        before: Counters = read_counters(self.mount, self.nic, self.disk)
        seen: dict[int, tuple[float, int, int]] = {}  # pid -> (cpu seconds, read chars, written chars) at the last sample
        with self.output.open("a", encoding="utf-8") as sink:
            while not self._stop.wait(self.interval_s):
                tree_cpu_s: float = 0.0
                tree_read: int = 0
                tree_write: int = 0
                rss: int = 0
                states: dict[str, int] = {"R": 0, "D": 0, "S": 0}
                alive: dict[int, tuple[float, int, int]] = {}
                children: list[psutil.Process] = me.children(recursive=True)
                for child in children:
                    try:
                        with child.oneshot():
                            times = child.cpu_times()
                            io = child.io_counters()
                            rss += child.memory_info().rss
                        now_cpu: float = times.user + times.system
                        last: tuple[float, int, int] = seen.get(child.pid, (0.0, 0, 0))
                        alive[child.pid] = (now_cpu, io.read_chars, io.write_chars)
                        tree_cpu_s += now_cpu - last[0]
                        tree_read += io.read_chars - last[1]
                        tree_write += io.write_chars - last[2]
                        for task in Path(f"/proc/{child.pid}/task").iterdir():
                            state: str = (task / "stat").read_text().rpartition(")")[2].split()[0]
                            states[state if state in states else "S"] += 1
                    except (psutil.NoSuchProcess, psutil.AccessDenied, FileNotFoundError, ProcessLookupError):
                        continue
                seen = alive
                after: Counters = read_counters(self.mount, self.nic, self.disk)
                dt: float = after.at_s - before.at_s
                cpu_dt: float = max(after.cpu_total_s - before.cpu_total_s, 1e-9)
                read_ops: int = after.nfs_read[0] - before.nfs_read[0]
                write_ops: int = after.nfs_write[0] - before.nfs_write[0]
                gpu: list[float | None] = list(self._gpu)
                sample: ResourceSample = ResourceSample(
                    t_s=after.at_s - start_s,
                    stage=self.stage,
                    cpu_busy_pct=100.0 * (after.cpu_busy_s - before.cpu_busy_s) / cpu_dt,
                    cpu_iowait_pct=100.0 * (after.cpu_iowait_s - before.cpu_iowait_s) / cpu_dt,
                    load_1m=os.getloadavg()[0],
                    mem_available_gb=psutil.virtual_memory().available / GB,
                    tree_cpu_cores=tree_cpu_s / dt,
                    tree_rss_gb=rss / GB,
                    tree_processes=len(children),
                    tree_threads_running=states["R"],
                    tree_threads_disk_wait=states["D"],
                    tree_threads_sleeping=states["S"],
                    tree_read_mbs=tree_read / dt / MB,
                    tree_write_mbs=tree_write / dt / MB,
                    nfs_read_mbs=(after.nfs_read[1] - before.nfs_read[1]) / dt / MB,
                    nfs_write_mbs=(after.nfs_write[1] - before.nfs_write[1]) / dt / MB,
                    nfs_read_ops=read_ops / dt,
                    nfs_write_ops=write_ops / dt,
                    nfs_read_rtt_ms=(after.nfs_read[2] - before.nfs_read[2]) / read_ops if read_ops else None,
                    nfs_write_rtt_ms=(after.nfs_write[2] - before.nfs_write[2]) / write_ops if write_ops else None,
                    net_rx_mbs=(after.net[0] - before.net[0]) / dt / MB,
                    net_tx_mbs=(after.net[1] - before.net[1]) / dt / MB,
                    disk_read_mbs=(after.disk[0] - before.disk[0]) * 512 / dt / MB,
                    disk_write_mbs=(after.disk[1] - before.disk[1]) * 512 / dt / MB,
                    disk_util_pct=100.0 * (after.disk[2] - before.disk[2]) / 1000.0 / dt,
                    gpu_util_pct=gpu[0],
                    gpu_mem_gb=gpu[1],
                    nvenc_pct=gpu[2],
                    nvdec_pct=gpu[3],
                )
                before = after
                self.samples.append(sample)
                sink.write(to_json(sample) + "\n")
                sink.flush()
