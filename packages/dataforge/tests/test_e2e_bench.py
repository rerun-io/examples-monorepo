"""The end-to-end bench's resource sampler, stage summaries and task lookup (no download, catalog or GPU)."""

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from serde.json import from_json

from dataforge.apis.e2e_bench import PixiTask, task_definition
from dataforge.bench_resources import ResourceSample, ResourceSampler, StageResources, summarise


def sample(**overrides: float | str | None) -> ResourceSample:
    """A sample with every field zero, except ``overrides``."""
    zero: ResourceSample = ResourceSample(
        t_s=0.0, stage="s", cpu_busy_pct=0.0, cpu_iowait_pct=0.0, load_1m=0.0, mem_available_gb=0.0, tree_cpu_cores=0.0, tree_rss_gb=0.0,
        tree_processes=0, tree_threads_running=0, tree_threads_disk_wait=0, tree_threads_sleeping=0, tree_read_mbs=0.0, tree_write_mbs=0.0,
        nfs_read_mbs=0.0, nfs_write_mbs=0.0, nfs_read_ops=0.0, nfs_write_ops=0.0, nfs_read_rtt_ms=None, nfs_write_rtt_ms=None,
        net_rx_mbs=0.0, net_tx_mbs=0.0, disk_read_mbs=0.0, disk_write_mbs=0.0, disk_util_pct=0.0, gpu_util_pct=None, gpu_mem_gb=None,
        nvenc_pct=None, nvdec_pct=None,
    )  # fmt: skip
    return replace(zero, **overrides)  # pyrefly: ignore[bad-argument-type]


def test_summarise_means_peaks_and_integrates_rates_skipping_missing_readings() -> None:
    samples: list[ResourceSample] = [sample(nfs_write_mbs=100.0, gpu_util_pct=40.0), sample(nfs_write_mbs=300.0, nfs_read_rtt_ms=2.0)]
    summary: StageResources = summarise(samples, interval_s=0.5)
    assert summary.samples == 2
    assert summary.mean["nfs_write_mbs"] == 200.0
    assert summary.peak["nfs_write_mbs"] == 300.0
    assert summary.total_gb["nfs_write"] == 0.2  # (100 + 300) MB/s x 0.5 s
    assert summary.mean["gpu_util_pct"] == 40.0  # the sample without a reading is left out
    assert summary.mean["nfs_read_rtt_ms"] == 2.0


def test_sampler_sees_a_busy_child_and_labels_its_stage(tmp_path: Path) -> None:
    sampler: ResourceSampler = ResourceSampler(tmp_path / "samples.jsonl", interval_s=0.2)
    sampler.start()
    sampler.stage = "busy"
    subprocess.run([sys.executable, "-c", "import time\nend = time.time() + 1.5\nwhile time.time() < end: pass"], check=True)
    sampler.stage = ""
    sampler.stop()
    lines: list[str] = (tmp_path / "samples.jsonl").read_text().splitlines()
    written: list[ResourceSample] = [from_json(ResourceSample, line) for line in lines]
    busy: list[ResourceSample] = [s for s in written if s.stage == "busy"]
    assert len(written) == len(sampler.samples) and busy
    assert max(s.tree_cpu_cores for s in busy) > 0.5
    assert max(s.tree_processes for s in busy) >= 1


def test_task_definition_reads_the_soma_x_tasks_thread_limits() -> None:
    definition: PixiTask = task_definition("dataforge-soma-x")
    assert definition.cmd == "python tools/apps/soma_x.py"
    assert definition.cwd.name == "dataforge" and (definition.cwd / definition.cmd.split()[1]).is_file()
    assert definition.env["OMP_NUM_THREADS"] == "2"
