from pathlib import Path

import pytest

import handtrack.apis.hand_stats_layer as hand_stats_layer


class _Reached(Exception):
    """The CLI got past its dataset check and asked for the catalog."""


def _no_catalog(url: str) -> None:
    raise _Reached(url)


@pytest.mark.parametrize("dataset", ["dataforge.full.hocap", "dataforge.full.gen-humanego", "gsi-six-view"])
def test_every_2d_keypoint_dataset_passes_the_dataset_check(dataset: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hand_stats_layer, "CatalogClient", _no_catalog)
    with pytest.raises(_Reached):
        hand_stats_layer.main(hand_stats_layer.Config(dataset, tmp_path / "layer", register=False))
    assert not (tmp_path / "layer").exists()


def test_a_hand_model_dataset_needs_no_layer(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hand profile"):
        hand_stats_layer.main(hand_stats_layer.Config("dataforge.full.umetrack", tmp_path / "layer", register=False))
