"""Gen-HumanWholeBody (``genrobot``): the DAS-Ego release with the SMPL-X body22 track; the converter is ``dataforge.das_ego``."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

from dataforge import paths
from dataforge.das_ego.dataset import DasEgoConfig, DasEgoDataset
from dataforge.das_ego.pose import POSE_LAYER


@dataclass
class GenrobotConfig(DasEgoConfig):
    """Gen-HumanWholeBody episodes, fetched from the Hub one at a time."""

    command: ClassVar[str] = "genrobot"
    """Registry key."""
    root: Path = field(default_factory=lambda: paths.raw_root() / "genrobot")
    """Local scratch: the manifest and the MCAPs being converted. Never the NAS."""
    _target: type = field(default_factory=lambda: GenrobotDataset)
    """Dataset instantiated by setup."""

    @property
    def smoke_segments(self) -> tuple[str, ...]:
        """Three small MCAPs from different task domains (the gated repository could not be read to pick by firmware)."""
        return (
            "d9b8ece34b9f4f1ead81c78bf725824c",  # the smallest MCAP of the release (26 MB)
            "980bee5b8746463284e393ba10a24d68",  # the stratified rule's first domain
            "7662521b694a42888df3815f980b7502",  # the stratified rule's second domain
        )


class GenrobotDataset(DasEgoDataset[GenrobotConfig]):
    """Gen-HumanWholeBody: body22 skeleton, hands, MANO, actions."""

    layers: tuple[str, ...] = (paths.BASE_LAYER, POSE_LAYER, paths.ACTIONS_LAYER, paths.PROJECTIONS_LAYER, paths.HAND_MESH_LAYER)
    """Publication and loading order."""

    final_per_raw: ClassVar[float] = 1.0
    """Unmeasured: no episode has been converted (the 2026-12-01 smoke run got 403 from the gated repo); Gen-HumanEgo's 0.93 is the nearest guide."""
