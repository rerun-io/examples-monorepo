"""``form_hoi_floor``: derive FORM-HOI ``floor`` layers from written base layers (no raw, no catalog)."""

from dataclasses import dataclass, field

from dataforge import paths
from dataforge.datasets.base import DataforgeDataset, select_recordings
from dataforge.datasets.form_hoi import DATASET, FormHoiConfig
from dataforge.datasets.form_hoi_layers import FLOOR_LAYER, write_floor
from dataforge.identity import SequenceIdentity


@dataclass
class Config:
    dataset: FormHoiConfig = field(default_factory=FormHoiConfig)
    force: bool = False


def main(config: Config) -> None:
    dataset, root = config.dataset.setup(), paths.output_root()
    assert isinstance(dataset, DataforgeDataset)
    for base in select_recordings(paths.layer_files(root / paths.BASE_LAYER, DATASET), DATASET, config.dataset.sequences):
        if (target := paths.rebuild_target(root / FLOOR_LAYER, base.stem, force=config.force)) is None:
            print(f"skip {base.stem}: floor exists (--force writes a new version)")
            continue
        with dataset.layer_recording(SequenceIdentity(DATASET, (base.stem.removeprefix(f"{DATASET}__"),)), FLOOR_LAYER, target) as rec:
            write_floor(rec, base)
        print(f"{base.stem}: floor -> {target}")
