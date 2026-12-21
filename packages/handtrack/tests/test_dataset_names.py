"""The camera layout follows the dataset under any catalog spelling: ``dataforge.<tier>.<name>`` or a sidecar's dashed name."""

from handtrack.data.catalog import HOT3D_QUEST3_LAYOUT, SHOW3D_LAYOUT, UMETRACK_LAYOUT, layout_for


def test_the_layout_follows_the_dataset_in_every_tier_and_spelling() -> None:
    assert layout_for("dataforge.full.show3d") is layout_for("dataforge.small.show3d") is layout_for("dataforge-show3d") is SHOW3D_LAYOUT
    assert layout_for("dataforge.full.hot3d-quest3") is layout_for("dataforge-hot3d-quest3-small") is HOT3D_QUEST3_LAYOUT
    assert layout_for("dataforge.full.umetrack") is layout_for("dataforge-umetrack") is UMETRACK_LAYOUT
