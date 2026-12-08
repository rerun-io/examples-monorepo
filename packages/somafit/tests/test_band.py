"""somafit stays in the accuracy band of upstream (``somafit.band``) on synthetic hands, same input, same process."""

import pytest
from helpers import DEVICES, Case, band, needs, synthetic_cases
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
