"""The per-cap calibration documents robocap-live and the recorder embed, against the catalog they come from."""

import pytest

from slam_rs.apis.robocap_calibration import Config, cap_serial, documents_per_cap, main


@pytest.mark.integration
def test_the_checked_in_cap_calibrations_are_the_catalogs(live_catalog: None) -> None:
    """Every cap in the catalog has a document, and each equals ``Calibration.from_catalog`` of its segments."""
    main(Config(check=True))


def test_segments_group_by_cap_and_must_agree() -> None:
    """Each cap's segments carry one calibration; a disagreement or a foreign id is refused by name."""
    a, b = "robocap__f408193e6447b3b0__s00000001", "robocap__fe6fede545c972fa__s00000025"
    assert documents_per_cap([(a, "A"), (b, "B"), (a.replace("01", "02"), "A")]) == {"f408193e6447b3b0": "A", "fe6fede545c972fa": "B"}
    with pytest.raises(ValueError, match="s00000002 and robocap__f408193e6447b3b0__s00000001 state different calibrations"):
        documents_per_cap([(a, "A"), (a.replace("01", "02"), "A2")])
    with pytest.raises(ValueError, match="'msd-index__MIO_others__MIO10' is not a RoboCap segment id"):
        cap_serial("msd-index__MIO_others__MIO10")
    with pytest.raises(ValueError, match="no RoboCap segment"):
        documents_per_cap([])
