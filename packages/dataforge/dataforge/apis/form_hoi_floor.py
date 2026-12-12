"""``form_hoi_floor``: write the FORM-HOI ``floor`` layer of converted segments from their base layers (no raw, no catalog).

The floor is a quad on the base layer's floor plane under its cameras (``form_hoi_layers.write_floor``), so a registered
tier gets the layer, or a new version of it (``--force``), without downloading the raw again.
"""

from dataclasses import dataclass, field
from pathlib import Path

from dataforge import paths
from dataforge.datasets.base import DataforgeDataset, select_recordings
from dataforge.datasets.form_hoi import DATASET, FormHoiConfig
from dataforge.datasets.form_hoi_layers import FLOOR_LAYER, write_floor
from dataforge.identity import SequenceIdentity


@dataclass
class Config:
    """Derive the ``floor`` layer of every converted FORM-HOI segment under ``DATAFORGE_OUTPUT_ROOT``."""

    dataset: FormHoiConfig = field(default_factory=FormHoiConfig)
    """``--dataset.sequences`` selects segments; nothing of the raw ``root`` is read."""
    force: bool = False
    """Write a new version of floors that exist (``floor/v<stamp>/``; register it with ``dataforge-register --replace``).
    A registered rrd is never rewritten (``paths.rebuild_target``)."""


def main(config: Config) -> None:
    """One floor file per base layer, beside the segment's other layers."""
    dataset: DataforgeDataset = config.dataset.setup()
    root: Path = paths.output_root()
    bases: list[Path] = select_recordings(paths.layer_files(root / paths.BASE_LAYER, DATASET), DATASET, config.dataset.sequences)
    for base in bases:
        target: Path | None = paths.rebuild_target(root / FLOOR_LAYER, base.stem, force=config.force)
        if target is None:
            print(f"skip {base.stem}: floor exists (--force writes a new version)")
            continue
        identity: SequenceIdentity = SequenceIdentity(DATASET, (base.stem.removeprefix(f"{DATASET}__"),))
        with dataset.layer_recording(identity, FLOOR_LAYER, target) as recording:
            write_floor(recording, base)
        print(f"{base.stem}: floor -> {target}")
