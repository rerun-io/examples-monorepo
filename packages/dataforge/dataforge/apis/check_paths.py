"""``dataforge-check-paths``: check every segment of an output root (``<root>/<layer>/<segment>.rrd``) against exoego:v2."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

from dataforge.path_check import Violation, check_segment, segment_layers
from dataforge.paths import output_root


@dataclass
class Config:
    """Check entity paths of converted layer files, reading only the files (no catalog)."""

    root: Path = field(default_factory=output_root)
    """One dataset's output root; defaults to ``DATAFORGE_OUTPUT_ROOT``."""
    segments: tuple[str, ...] = ()
    """Segments to check; all segments under ``root`` when empty."""


def main(config: Config) -> None:
    """Print each segment's violations; exit 1 when any segment has one."""
    found: dict[str, dict[str, Path]] = segment_layers(config.root)
    missing: list[str] = [segment for segment in config.segments if segment not in found]
    if missing:
        sys.exit(f"no layer files under {config.root} for {missing}")
    segments: tuple[str, ...] = config.segments or tuple(found)
    failed: int = 0
    for segment in segments:
        violations: list[Violation] = check_segment(found[segment])
        failed += bool(violations)
        print(f"{'FAIL' if violations else 'ok  '} {segment} ({', '.join(sorted(found[segment]))})")
        for violation in violations:
            print(f"     {violation.rule}: {violation.detail}")
    print(f"{failed} of {len(segments)} segments break a rule")
    if failed:
        sys.exit(1)
