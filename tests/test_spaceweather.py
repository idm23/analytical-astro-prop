"""The CSSI space weather: the file's values as NRLMSISE-00 takes them, around the
geomagnetic storm of May 2024."""

import pytest

from analytical_astro_prop.spaceweather import CssiSpaceWeather, cssi
from analytical_astro_prop.timescales import DAY, Epoch

pytestmark = pytest.mark.data

# 2024-05-10 and -11: 3-hourly Ap, daily Ap, observed F10.7, its 81-day centred average
MAY_10 = ((12, 12, 9, 7, 22, 179, 300, 300), 105, 223.4, 176.2)
MAY_11 = ((400, 236, 236, 400, 300, 236, 179, 179), 271, 213.7, 177.1)


def test_the_storm() -> None:
    """The May 2024 storm's indices are the file's."""
    sw = cssi()
    e = Epoch.from_utc(2024, 5, 11, 4, 30)
    assert sw.daily_flux(e) == MAY_10[2]                # the day before's
    assert sw.average_flux(e) == MAY_11[3]
    ap = sw.ap(e)
    assert ap[:5] == [MAY_11[1], MAY_11[0][1], MAY_11[0][0], MAY_10[0][7], MAY_10[0][6]]
    for k, back in ((5, 12), (6, 36)):
        start = e + -back * 3600.0
        assert ap[k] == sum(sw.three_hourly_ap(start + -3 * 3600.0 * i) for i in range(8)) / 8


def test_constant_over_three_hours() -> None:
    """The inputs are constant over each 3-hour cell."""
    sw = cssi()
    for hour in range(0, 24, 3):
        a, b = CssiSpaceWeather.cell(Epoch.from_utc(2024, 5, 10, hour, 59))
        assert a == Epoch.from_utc(2024, 5, 10, hour) and b - a == 3 * 3600.0
        assert sw.inputs(a + 1.0) == sw.inputs(b + -1.0)
    assert sw.inputs(Epoch.from_utc(2024, 5, 11, 2, 59)) != sw.inputs(Epoch.from_utc(2024, 5, 11, 3, 1))


def test_the_file_and_its_ends() -> None:
    """The file covers its dates and refuses others."""
    sw = cssi()
    assert sw.first == Epoch.from_utc(1957, 10, 1)
    assert sw.last_observed - sw.first > 60 * 365 * DAY
    assert sw.last_daily - sw.last_observed > 0
    with pytest.raises(ValueError):
        sw.inputs(sw.first + -DAY)
