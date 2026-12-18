"""The per-cap calibration documents robocap-live and the recorder embed, against the catalog they come from."""

import pytest

from slam_rs.apis.robocap_calibration import Config, main


@pytest.mark.integration
def test_the_checked_in_cap_calibrations_are_the_catalogs(live_catalog: None) -> None:
    """Every cap in the catalog has a document, and each equals ``Calibration.from_catalog`` of its segments."""
    main(Config(check=True))
