"""Catalog names are ``dataforge.<tier>.<name>``: the camera layout follows the name, whatever the tier."""

from handtrack.data.catalog import HOT3D_QUEST3_LAYOUT, SHOW3D_LAYOUT, UMETRACK_LAYOUT, layout_for


def test_the_layout_follows_the_dataset_in_every_tier() -> None:
    assert layout_for("dataforge.full.show3d") is layout_for("dataforge.small.show3d") is SHOW3D_LAYOUT
    assert layout_for("dataforge.full.hot3d-quest3") is layout_for("dataforge.smoke.hot3d-quest3") is HOT3D_QUEST3_LAYOUT
    assert layout_for("dataforge.full.umetrack") is layout_for("dataforge.1000gb.umetrack") is UMETRACK_LAYOUT
