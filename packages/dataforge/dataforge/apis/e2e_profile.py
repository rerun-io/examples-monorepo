"""``dataforge-e2e-profile``: rank where each stage of a profiled ``dataforge-e2e-bench`` run spent its time.

Reads the py-spy raw collapsed stacks of ``<run>/profiles/<stage>.txt`` (``--idle --threads --subprocesses``: every thread
of every process, idle included, one line per distinct stack with its sample count) and prints, per stage, the seconds of
each process's threads and the top functions (inclusive and self, line numbers dropped) of the threads that match
``--thread`` (``MainThread`` by default: the stage's critical path in the root process and in each worker process).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

FRAME_LINE: re.Pattern[str] = re.compile(r":\d+\)$")
"""The ``:<line>`` before a frame's closing parenthesis."""
PROCESS: re.Pattern[str] = re.compile(r'process (\d+):"([^"]*)"')
"""A process frame; its quoted command line may hold ``;`` (``python -c "...; spawn_main(...)"``), the frame separator."""


@dataclass
class Config:
    """Summarise a profiled run's stacks."""

    run_dir: Path
    """A ``dataforge-e2e-bench --profile`` run directory (holds ``profiles/``)."""
    rate: int = 100
    """The py-spy sampling rate of the run (``--py-spy-rate``)."""
    top: int = 20
    """Functions listed per stage and ranking."""
    thread: str = "MainThread"
    """Threads whose functions are ranked (substring of py-spy's thread label)."""


def main(config: Config) -> None:
    """Print each stage's thread seconds and its top inclusive and self functions."""
    for path in sorted((config.run_dir / "profiles").glob("*.txt")):
        threads: Counter[str] = Counter()
        inclusive: Counter[str] = Counter()
        own: Counter[str] = Counter()
        for line in path.read_text(errors="replace").splitlines():  # py-spy copies raw bytes of non-UTF-8 strings
            stack, _, count_text = line.rpartition(" ")
            if not stack or not count_text.isdigit():  # a frame string holding a newline splits its line: skip the pieces
                continue
            count: int = int(count_text)
            commands: dict[str, str] = dict(PROCESS.findall(stack))
            # --subprocesses nests each child under its parents: "process <a>:...;process <b>:...;thread (<tid>): <name>;<frames>"
            frames: list[str] = PROCESS.sub(lambda match: f"process {match[1]}", stack).split(";")
            at: int = next((index for index, frame in enumerate(frames) if frame.startswith("thread (")), len(frames))
            process: str = frames[at - 1] if at > 0 else "?"
            command: str = commands.get(process.removeprefix("process "), "")
            command = "spawn worker" if "spawn_main" in command else "resource tracker" if "resource_tracker" in command else command.split(" --sequences")[0][:80]
            label: str = frames[at].split(": ", 1)[-1] if at < len(frames) else "?"
            threads[f"{process} {command} {label}"] += count
            if config.thread not in label:
                continue
            functions: list[str] = [FRAME_LINE.sub(")", frame) for frame in frames[at + 1 :]]
            for function in dict.fromkeys(functions):
                inclusive[function] += count
            own[functions[-1] if functions else "(idle, no Python frame)"] += count
        print(f"== {path.stem}: {sum(threads.values()) / config.rate:.1f} thread-seconds in {len(threads)} threads")
        for name, count in threads.most_common(8):
            print(f"   {count / config.rate:7.1f} s  {name}")
        print(f"   -- top inclusive ({config.thread})")
        for name, count in inclusive.most_common(config.top):
            print(f"   {count / config.rate:7.1f} s  {name[:150]}")
        print(f"   -- top self ({config.thread})")
        for name, count in own.most_common(config.top):
            print(f"   {count / config.rate:7.1f} s  {name[:150]}")
