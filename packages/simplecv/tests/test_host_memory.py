"""The free host memory a training may take, read from the machine and from the unit it runs in."""

from pathlib import Path

import pytest

from simplecv import host_memory


def test_a_units_limit_counts_and_its_file_cache_does_not(tmp_path: Path) -> None:
    (tmp_path / "meminfo").write_text("MemTotal: 190000000 kB\nMemAvailable: 100000000 kB\n")
    (tmp_path / "self").write_text("0::/app.slice/app.service\n")
    unit: Path = tmp_path / "cg" / "app.slice" / "app.service"
    unit.mkdir(parents=True)
    (unit.parent / "memory.max").write_text("max\n")
    (unit / "memory.max").write_text("70000000000\n")
    (unit / "memory.current").write_text("49000000000\n")
    (unit / "memory.stat").write_text("anon 14000000000\ninactive_file 20000000000\nactive_file 14000000000\n")
    assert host_memory.available_bytes(tmp_path / "meminfo", tmp_path / "cg", tmp_path / "self") == 55_000_000_000
    (unit / "memory.max").unlink()  # a group without the memory controller below the one with the limit
    (unit.parent / "memory.max").write_text("60000000000\n")
    (unit.parent / "memory.current").write_text("10000000000\n")
    (unit.parent / "memory.stat").write_text("inactive_file 0\nactive_file 0\n")
    assert host_memory.available_bytes(tmp_path / "meminfo", tmp_path / "cg", tmp_path / "self") == 50_000_000_000
    (unit.parent / "memory.max").write_text("max\n")
    assert host_memory.available_bytes(tmp_path / "meminfo", tmp_path / "cg", tmp_path / "self") == 102_400_000_000


def test_a_short_host_is_refused_with_both_numbers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 20_000_000_000)
    host_memory.require_host_memory(12_000_000_000, "training 48 views")
    with pytest.raises(host_memory.HostMemoryError, match="training 48 views needs 13 GB of RAM and 8 GB to spare, but only 20 GB are free"):
        host_memory.require_host_memory(13_000_000_000, "training 48 views")
    monkeypatch.setattr(host_memory, "available_bytes", lambda: 1)
    host_memory.require_host_memory(0, "views that stay on the GPU")
