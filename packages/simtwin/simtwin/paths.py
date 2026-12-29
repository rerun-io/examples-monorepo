"""Canonical paths for simtwin inputs, scratch workspaces, and outputs."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

MAIN_EPISODE: str = "2026-02-20_17-04-41_blue_trash_can_drag_003"
SECOND_EPISODE: str = "2026-04-07_13-27-49_big_fish_hook_rotate_01"

DEFAULT_FORM_HOI_RAW_ROOT: Path = Path(os.environ.get("SIMTWIN_RAW_ROOT", "data/form-hoi"))
DEFAULT_DATAFORGE_SMALL_ROOT: Path = Path(os.environ.get("SIMTWIN_DATAFORGE_ROOT", "data/dataforge-small/form-hoi"))
DEFAULT_SCRATCH_ROOT: Path = Path(os.environ.get("SIMTWIN_SCRATCH_ROOT", "run_out"))
DEFAULT_BLENDER_BIN: Path = Path(os.environ.get("SIMTWIN_BLENDER_BIN", shutil.which("blender") or "blender"))


def episode_raw_dir(episode_id: str, raw_root: Path = DEFAULT_FORM_HOI_RAW_ROOT) -> Path:
    """Return the read-only raw directory for one FORM-HOI episode."""
    return raw_root / episode_id


def episode_small_layer(
    episode_id: str,
    layer: str,
    small_root: Path = DEFAULT_DATAFORGE_SMALL_ROOT,
) -> Path:
    """Return the read-only dataforge-small layer `.rrd` path for one FORM-HOI episode."""
    return small_root / layer / f"form-hoi__{episode_id}.rrd"


def episode_work_dir(episode_id: str, scratch_root: Path = DEFAULT_SCRATCH_ROOT) -> Path:
    """Return the scratch working directory for one episode."""
    return scratch_root / "work" / episode_id


def episode_out_dir(episode_id: str, scratch_root: Path = DEFAULT_SCRATCH_ROOT) -> Path:
    """Return the deliverable output directory for one episode."""
    return scratch_root / "out" / episode_id


def recording_id_for_episode(dataset: str, episode_id: str) -> str:
    """Return the dataforge-compatible Rerun recording ID."""
    return f"{dataset}__{episode_id}"
