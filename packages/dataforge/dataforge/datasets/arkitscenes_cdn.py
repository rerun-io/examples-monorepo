"""ARKitScenes raw download from Apple's CDN, moved from ``arkitscenes_download.download_dataset``.

Adapted from the official Apple downloader (https://github.com/apple/ARKitScenes/blob/main/download_data.py). The raw
root mirrors the CDN's ``raw/`` folder: ``<root>/metadata.csv`` and ``<root>/<fold>/<video_id>/<asset>``. Transfers shell
out to ``curl`` (resumable, retrying).
"""

from __future__ import annotations

import csv
import shutil
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Final, TypeAlias

ARKITSCENES_URL: Final = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1"
"""Base URL for all v1 ARKitScenes assets."""
METADATA_FILE: Final = "metadata.csv"
"""The release's per-capture table (fold, visit, sky direction, laser scans), at the raw root."""

RawAsset: TypeAlias = str
"""One asset kind of the raw dataset (see ``ALL_ASSETS`` for the full set)."""

# The 11 per-frame / per-sequence assets that ship as zip archives. Each extracts
# into a folder of the same name (minus ``.zip``) under the video directory.
ZIP_ASSETS: Final[frozenset[str]] = frozenset(
    {
        "confidence",
        "highres_depth",
        "lowres_depth",
        "lowres_wide",
        "lowres_wide_intrinsics",
        "ultrawide",
        "ultrawide_intrinsics",
        "vga_wide",
        "vga_wide_intrinsics",
        "wide",
        "wide_intrinsics",
    }
)
"""Assets delivered as ``<asset>.zip`` and extracted into ``<asset>/``."""

# High-resolution assets that only exist for the ~2,257 upsampling sequences.
UPSAMPLING_ONLY_ASSETS: Final[frozenset[str]] = frozenset({"highres_depth", "wide", "wide_intrinsics"})
"""Assets present only when ``metadata.is_in_upsampling`` is true."""

# Sequences for which the 3dod-derived assets (mesh / annotation / trajectory)
# were never released. Copied verbatim from Apple's downloader.
MISSING_3DOD_VIDEO_IDS: Final[frozenset[str]] = frozenset(
    {
        "47334522",
        "47334523",
        "42897421",
        "45261582",
        "47333152",
        "47333155",
        "48458535",
        "48018733",
        "47429677",
        "48458541",
        "42897848",
        "47895482",
        "47333960",
        "47430089",
        "42899148",
        "42897612",
        "42899153",
        "42446164",
        "48018149",
        "47332198",
        "47334515",
        "45663223",
        "45663226",
        "45663227",
    }
)
"""Video ids missing the mesh / annotation / ``lowres_wide.traj`` assets."""


@dataclass(slots=True, frozen=True)
class VideoMetadata:
    """One row of the raw dataset ``metadata.csv``."""

    video_id: str
    """8-digit sequence id, used verbatim in asset URLs and local paths."""
    visit_id: str
    """Venue id shared by sequences of the same room; ``"NA"`` when absent."""
    fold: str
    """Split the sequence belongs to — ``"Training"`` or ``"Validation"``."""
    sky_direction: str
    """Gravity/sky direction tag (``Up``/``Down``/``Left``/``Right``)."""
    has_laser_scanner_point_clouds: bool
    """Whether Faro laser-scan point clouds exist for this sequence's venue."""
    is_in_upsampling: bool
    """Whether the high-res (``highres_depth``/``wide``) assets are available."""
    is_in_threedod: bool
    """Whether the sequence is part of the 3D object detection subset."""


@dataclass(slots=True, frozen=True)
class PlannedDownload:
    """One pending raw asset download."""

    video_id: str
    """Sequence identifier owning the asset."""
    asset: RawAsset
    """Requested raw asset kind."""
    filename: str
    """Remote and local asset filename."""
    url: str
    """Fully-qualified asset URL."""
    dst_path: Path
    """Local destination path."""
    is_zip: bool
    """Whether the downloaded file must be extracted."""


def _parse_bool(value: str) -> bool:
    """Parse a CSV truthiness cell (``True``/``False``/``1``/``0``) into a bool."""
    return value.strip().lower() in {"true", "1", "1.0", "yes"}


def download_file(url: str, dst_path: Path) -> int | None:
    """Download ``url`` to ``dst_path`` with curl (resumable, retrying).

    Returns:
        The downloaded size in bytes on success (or the on-disk size if the
        file already exists); None if the asset is unavailable (HTTP 4xx) or
        the transfer failed after retries. Test ``is None``, not truthiness —
        a zero-byte file is a success.
    """
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if dst_path.exists():
        return dst_path.stat().st_size

    part_path: Path = dst_path.parent / (dst_path.name + ".part")
    command: list[str] = [
        "curl",
        "-L",
        "--fail",
        "--no-progress-meter",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--retry-connrefused",
        "-C",
        "-",
        "-o",
        str(part_path),
        url,
    ]
    returncode: int = subprocess.run(command, check=False).returncode
    if returncode == 0:
        size: int = part_path.stat().st_size
        part_path.rename(dst_path)
        return size
    if returncode == 22:  # curl --fail: server returned HTTP >= 400
        part_path.unlink(missing_ok=True)
        print(f"    unavailable (HTTP error): {url}")
        return None
    print(f"    transfer failed (curl exit {returncode}; keeping .part for resume): {url}")
    return None


def extract_zip(zip_path: Path, video_dir: Path, folder_name: str) -> None:
    """Extract an asset archive into ``video_dir/<folder_name>/`` atomically.

    Every ARKitScenes asset zip wraps its files in a single top-level directory
    named after the asset. Extraction goes to a hidden staging directory first,
    then that directory is renamed into place, so an interrupted extraction can
    never leave a partial ``<folder_name>/`` that later looks complete.

    Args:
        zip_path: Path to the downloaded ``.zip``.
        video_dir: The sequence directory that should contain ``<folder_name>/``.
        folder_name: Final folder name (the asset name, i.e. zip name minus ``.zip``).
    """
    staging: Path = video_dir / f".{folder_name}.extracting"
    if staging.exists():
        shutil.rmtree(staging)
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(staging)

    final_dir: Path = video_dir / folder_name
    wrapped: Path = staging / folder_name
    # Move the extracted tree into its final location, then drop the staging dir.
    (wrapped if wrapped.is_dir() else staging).rename(final_dir)
    shutil.rmtree(staging, ignore_errors=True)


def asset_to_filename(video_id: str, asset: RawAsset, metadata: VideoMetadata) -> str | None:
    """Resolve the remote filename for ``asset``, or None if not applicable.

    Handles the two gating rules from Apple's downloader: high-res assets only
    exist for upsampling sequences, and mesh/annotation/trajectory are missing
    for a fixed list of sequences.
    """
    if asset in UPSAMPLING_ONLY_ASSETS and not metadata.is_in_upsampling:
        return None
    if asset in ZIP_ASSETS:
        return f"{asset}.zip"
    if asset == "mov":
        return f"{video_id}.mov"
    if asset == "mesh":
        return None if video_id in MISSING_3DOD_VIDEO_IDS else f"{video_id}_3dod_mesh.ply"
    if asset == "annotation":
        return None if video_id in MISSING_3DOD_VIDEO_IDS else f"{video_id}_3dod_annotation.json"
    if asset == "lowres_wide.traj":
        return None if video_id in MISSING_3DOD_VIDEO_IDS else "lowres_wide.traj"
    raise ValueError(f"Unknown raw asset: {asset!r}")


def asset_url(metadata: VideoMetadata, filename: str) -> str:
    """Apple CDN URL of one capture's asset file (``filename`` from :func:`asset_to_filename`)."""
    return f"{ARKITSCENES_URL}/raw/{metadata.fold}/{metadata.video_id}/{filename}"


def plan_video_downloads(metadata: VideoMetadata, assets: tuple[RawAsset, ...], root: Path) -> list[PlannedDownload]:
    """Plan the still-pending applicable assets for one sequence under the raw ``root``."""
    video_dir: Path = root / metadata.fold / metadata.video_id
    plans: list[PlannedDownload] = []
    for asset in dict.fromkeys(assets):
        filename: str | None = asset_to_filename(metadata.video_id, asset, metadata)
        if filename is None:
            continue
        is_zip: bool = filename.endswith(".zip")
        dst_path: Path = video_dir / filename
        extracted_path: Path = video_dir / filename.removesuffix(".zip")
        if (is_zip and extracted_path.is_dir()) or (not is_zip and dst_path.exists()):
            continue
        plans.append(PlannedDownload(metadata.video_id, asset, filename, asset_url(metadata, filename), dst_path, is_zip))
    return plans


def fetch_metadata(root: Path) -> Path:
    """Download (if absent) the raw dataset ``metadata.csv`` to ``<root>/metadata.csv`` and return its path."""
    csv_path: Path = root / METADATA_FILE
    if download_file(f"{ARKITSCENES_URL}/raw/{METADATA_FILE}", csv_path) is None:
        raise RuntimeError(f"Failed to download raw {METADATA_FILE}")
    return csv_path


def load_metadata(csv_path: Path) -> dict[str, VideoMetadata]:
    """Parse the raw dataset ``metadata.csv``.

    Returns:
        Mapping from ``video_id`` to its parsed :class:`VideoMetadata`.
    """

    metadata: dict[str, VideoMetadata] = {}
    with csv_path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            video_id: str = row["video_id"].strip()
            metadata[video_id] = VideoMetadata(
                video_id=video_id,
                visit_id=row["visit_id"].strip(),
                fold=row["fold"].strip(),
                sky_direction=row.get("sky_direction", "").strip(),
                has_laser_scanner_point_clouds=_parse_bool(row["has_laser_scanner_point_clouds"]),
                is_in_upsampling=_parse_bool(row["is_in_upsampling"]),
                is_in_threedod=_parse_bool(row["is_in_threedod"]),
            )
    return metadata


def download_video(metadata: VideoMetadata, plans: list[PlannedDownload], root: Path) -> list[str]:
    """Download an already-filtered list of pending assets for one sequence into ``<root>/<fold>/<video_id>``.

    Assets already present on disk (extracted folder for zips, file for the
    rest) are skipped, so the call is idempotent and resumable. A zip is
    deleted once extracted.

    Returns:
        The assets whose transfer failed (unavailable or out of retries); the others are on disk.
    """
    video_dir: Path = root / metadata.fold / metadata.video_id
    failed: list[str] = []
    for plan in plans:
        # Plans snapshot disk state at planning time; re-check just before the
        # transfer so an asset landed since then (or planned twice) is skipped
        # instead of re-downloaded and re-extracted onto the existing directory.
        extracted_dir: Path = video_dir / plan.filename.removesuffix(".zip")
        if (plan.is_zip and extracted_dir.is_dir()) or (not plan.is_zip and plan.dst_path.exists()):
            continue
        if download_file(plan.url, plan.dst_path) is None:
            failed.append(plan.asset)
            continue
        if plan.is_zip:
            extract_zip(plan.dst_path, video_dir, plan.filename.removesuffix(".zip"))
            plan.dst_path.unlink(missing_ok=True)
    return failed
