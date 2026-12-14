"""The memory watchdog: kill viewnext-app when MemAvailable falls under the floor, and log one sample a minute."""

from pathlib import Path

from viewnext_rerun.watchdog import Watchdog, mem_available_mib

MEMINFO: str = """MemTotal:       127535356 kB
MemFree:         1048576 kB
MemAvailable:    3145727 kB
Buffers:           12345 kB
"""


def test_mem_available_is_read_in_whole_mib() -> None:
    assert mem_available_mib(MEMINFO) == 3071  # 3 145 727 kB = 3071.99 MiB, rounded down as awk int() does


class App:
    """A stand-in for `systemctl --user` on viewnext-app."""

    def __init__(self, active: bool) -> None:
        self.active: bool = active
        self.asked: int = 0
        self.kills: int = 0

    def is_active(self) -> bool:
        self.asked += 1
        return self.active

    def kill(self) -> None:
        self.kills += 1


def _watchdog(app: App, lines: list[str]) -> Watchdog:
    return Watchdog(floor_mib=3072, is_active=app.is_active, kill=app.kill, log=lines.append, now=lambda: "2026-12-04T18:00:00+00:00")


def test_below_the_floor_the_running_app_is_killed_and_the_kill_logged() -> None:
    app, lines = App(active=True), []
    _watchdog(app, lines).tick(1, 3071)
    assert app.kills == 1
    assert lines == ["2026-12-04T18:00:00+00:00 MemAvailable 3071 MiB < 3072 MiB: stopping viewnext-rerun-app"]


def test_below_the_floor_with_the_app_down_nothing_is_killed() -> None:
    app, lines = App(active=False), []
    _watchdog(app, lines).tick(1, 1000)
    assert (app.kills, lines) == (0, [])


def test_at_or_above_the_floor_systemd_is_not_even_asked() -> None:
    app, lines = App(active=True), []
    _watchdog(app, lines).tick(1, 3072)
    assert (app.asked, app.kills, lines) == (0, 0, [])


def test_one_sample_is_logged_a_minute() -> None:
    app, lines = App(active=True), []
    watchdog: Watchdog = _watchdog(app, lines)
    for second in range(121):
        watchdog.tick(second, 50_000)
    assert lines == ["2026-12-04T18:00:00+00:00 MemAvailable 50000 MiB"] * 3


def test_a_kill_on_a_sample_second_logs_both_lines_kill_first() -> None:
    app, lines = App(active=True), []
    _watchdog(app, lines).tick(60, 2000)
    assert lines == [
        "2026-12-04T18:00:00+00:00 MemAvailable 2000 MiB < 3072 MiB: stopping viewnext-rerun-app",
        "2026-12-04T18:00:00+00:00 MemAvailable 2000 MiB",
    ]


def test_the_log_file_appends_one_line_per_entry(tmp_path: Path) -> None:
    from viewnext_rerun.watchdog import file_logger

    log = file_logger(tmp_path / "logs" / "watchdog.log")
    log("first")
    log("second")
    assert (tmp_path / "logs" / "watchdog.log").read_text() == "first\nsecond\n"
