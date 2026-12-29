"""Tyro CLI entrypoint for building Round-2 person.html."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from simtwin.paths import MAIN_EPISODE, episode_work_dir
from simtwin.person_page import PersonPageConfig, build_person_page


@dataclass
class Config:
    """Configuration for building person.html."""

    baseline_report: Path = episode_work_dir(MAIN_EPISODE) / "person_r2/step0/baseline_report.json"
    """Path to Step 0 baseline_report.json."""
    baseline_crops_dir: Path = episode_work_dir(MAIN_EPISODE) / "person_r2/step0/crops_r1"
    """Directory of Step 0 100%-zoom crop PNGs."""
    site_dir: Path = Path("/tmp/fleet-artifacts/simtwin")
    """Target site directory (writes person.html and person_assets/)."""
    current_report: Path | None = None
    """Optional Round-2 evaluation report for before/after display."""
    current_crops_dir: Path | None = None
    """Optional Round-2 crop directory for before/after display."""
    wip: bool = True
    """Show work-in-progress badge."""
    now: str = "Step 0 baseline measured; starting Step 1 pose & exposure alignment"
    """Short status note inside WIP badge."""
    plan_notes: str = ""
    """Optional HTML notes for Round-2 plan section."""


def main(config: Config) -> None:
    out = build_person_page(
        PersonPageConfig(
            baseline_report=config.baseline_report,
            baseline_crops_dir=config.baseline_crops_dir,
            site_dir=config.site_dir,
            current_report=config.current_report,
            current_crops_dir=config.current_crops_dir,
            wip=config.wip,
            now=config.now,
            plan_notes=config.plan_notes,
        )
    )
    print(f"Wrote {out}", flush=True)
