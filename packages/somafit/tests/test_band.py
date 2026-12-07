"""somafit stays in the accuracy band of upstream (``somafit.band``) on synthetic hands, same input, same process."""

import pytest
from helpers import DEVICES, Case, band, needs, synthetic_case, synthetic_cases
from hypothesis import HealthCheck, given, settings

from somafit import Device

BAND_SETTINGS = settings(deadline=None, max_examples=12, suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("device", DEVICES)
@BAND_SETTINGS
@given(case=synthetic_cases())
def test_synthetic_mano_hands_stay_in_band(device: Device, case: Case) -> None:
    needs(device)
    report = band(device, case)
    assert report.ok, f"{device} out of band on {case!r}: {report.summary()}"


@pytest.mark.integration
@pytest.mark.usefixtures("assets")
@pytest.mark.parametrize("device", ["gpu"])
@pytest.mark.parametrize("amplitude", [1.5, 2.5])
def test_finger_poses_beyond_the_anatomical_range_stay_in_the_per_call_band(device: Device, amplitude: float) -> None:
    """The documented limit (README): past the strategies' range, single frames can land on another solution than upstream's
    (up to 0.8 mm and 5 deg), which the per-call p99 and the 1 % term let through. This holds the per-call band there."""
    needs(device)
    report = band(device, synthetic_case("left", True, 256, seed=7, amplitude=amplitude))
    assert report.ok, report.summary()
