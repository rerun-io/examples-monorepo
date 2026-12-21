"""``form_hoi_floor``: derive FORM-HOI ``floor`` layers from written base layers (no raw, no catalog)."""

from dataclasses import dataclass, field
from pathlib import Path

from dataforge import paths
from dataforge.datasets.base import DataforgeDataset, select_recordings
from dataforge.datasets.form_hoi import DATASET, FormHoiConfig
from dataforge.datasets.form_hoi_layers import FLOOR_LAYER, publish_floor
from dataforge.identity import SequenceIdentity
from dataforge.timing import SequenceTimer


@dataclass
class Config:
    dataset: FormHoiConfig = field(default_factory=FormHoiConfig)
    force: bool = False


def main(config: Config) -> None:
    dataset: DataforgeDataset = config.dataset.setup()
    root: Path = paths.output_root()
    for base in select_recordings(paths.layer_files(root / paths.BASE_LAYER, DATASET), DATASET, config.dataset.sequences):
        if (target := paths.rebuild_target(root / FLOOR_LAYER, base.stem, force=config.force)) is None:
            print(f"skip {base.stem}: floor exists (--force writes a new version)")
            continue
        identity: SequenceIdentity = SequenceIdentity(DATASET, (base.stem.removeprefix(f"{DATASET}__"),))
        dataset.timer = SequenceTimer()
        if publish_floor(dataset, identity, base, target):
            print(f"{base.stem}: floor -> {target}")
        else:
            print(f"skip {base.stem}: floor published concurrently")
