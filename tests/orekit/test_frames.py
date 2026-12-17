"""Time scales, Earth orientation and frames against Orekit (IERS 2010 conventions,
simple EOP: no tidal corrections), at random dates from 1990 to 2026.

The rotation agrees to a few 1e-12 rad, set by Orekit: its Earth rotation angle
takes TAI seconds since J2000 as one double (about 1e-7 s of resolution today).
The precession-nutation and the polar motion agree to round-off.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from analytical_astro_prop import EARTH, Gravity, eop, frames, orekit
from analytical_astro_prop.frames import q_matrix, rot1, rot2, rot3
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray
from tests.test_frames import EarthFixedZonals

if TYPE_CHECKING:
    from org.orekit.frames import EOPHistory, Frame
    from org.orekit.time import AbsoluteDate, TimeScale

pytestmark = pytest.mark.orekit


def _matrix(src: "Frame", dst: "Frame", date: "AbsoluteDate") -> FloatArray:
    tr = src.getTransformTo(dst, date)
    return np.array([orekit.array(tr.transformVector(orekit.vector(e))) for e in np.eye(3)]).T


def _angle(a_mat: FloatArray, b_mat: FloatArray) -> float:
    return np.linalg.norm(a_mat @ b_mat.T - np.eye(3)) / math.sqrt(2)


@dataclass(frozen=True)
class _Orekit:
    utc: "TimeScale"
    tdb: "TimeScale"
    ut1: "TimeScale"
    gcrf: "Frame"
    cirf: "Frame"
    tirf: "Frame"
    itrf: "Frame"
    eme2000: "Frame"
    eop: "EOPHistory"


@pytest.fixture(scope="module")
def ok(jvm: None) -> _Orekit:
    """Orekit's frames, time scales and Earth orientation history."""
    from org.orekit.frames import FramesFactory
    from org.orekit.time import TimeScalesFactory
    from org.orekit.utils import IERSConventions
    conventions = IERSConventions.IERS_2010
    return _Orekit(
        utc=TimeScalesFactory.getUTC(),
        tdb=TimeScalesFactory.getTDB(),
        ut1=TimeScalesFactory.getUT1(conventions, True),
        gcrf=FramesFactory.getGCRF(),
        cirf=FramesFactory.getCIRF(conventions, True),
        tirf=FramesFactory.getTIRF(conventions, True),
        itrf=FramesFactory.getITRF(conventions, True),
        eme2000=FramesFactory.getEME2000(),
        eop=FramesFactory.getEOPHistory(conventions, True),
    )


def _dates(n: int, seed: int) -> Iterator[tuple[Epoch, tuple[int, int, int, int, int, float]]]:
    rng = np.random.default_rng(seed)
    for _ in range(n):
        m = rng.uniform(47900.0, 61700.0)
        e = Epoch.tai(int(m), (m % 1) * 86400.0)
        yield e, e.utc()


def test_time_scales(ok: _Orekit) -> None:
    """UTC, TT and TDB offsets match Orekit's at random dates."""
    from org.orekit.time import AbsoluteDate
    for e, (y, mo, d, h, mi, s) in _dates(200, 0):
        date = AbsoluteDate(y, mo, d, h, mi, s, ok.utc)
        assert date.durationFrom(AbsoluteDate.J2000_EPOCH) == pytest.approx(e - Epoch.j2000(), abs=1e-9)
        assert ok.tdb.offsetFromTAI(date).toDouble() - 32.184 == pytest.approx(e.tdb_minus_tt(), abs=1e-13)
        assert ok.ut1.offsetFromTAI(date).toDouble() == pytest.approx(
            eop.iers2010().at(e.mjd_utc()).ut1_tai, abs=1e-8)


def test_earth_orientation_parameters(ok: _Orekit) -> None:
    """Interpolated Earth orientation parameters match Orekit's."""
    from org.orekit.time import AbsoluteDate
    table = eop.iers2010()
    for e, (y, mo, d, h, mi, s) in _dates(300, 1):
        date = AbsoluteDate(y, mo, d, h, mi, s, ok.utc)
        q = table.at(e.mjd_utc())
        pc = ok.eop.getPoleCorrection(date)
        dxdy = ok.eop.getNonRotatinOriginNutationCorrection(date)
        assert (q.xp, q.yp) == pytest.approx((pc.getXp(), pc.getYp()), abs=1e-13)
        assert (q.dx, q.dy) == pytest.approx((dxdy[0], dxdy[1]), abs=1e-14)


def test_gcrf_to_itrf_and_its_parts(ok: _Orekit) -> None:
    """The rotation to the Earth-fixed frame, and each angle in it, match Orekit's."""
    from org.orekit.time import AbsoluteDate
    eo = frames.EarthOrientation()
    for e, (y, mo, d, h, mi, s) in _dates(100, 2):
        date = AbsoluteDate(y, mo, d, h, mi, s, ok.utc)
        p = eo.parameters(e)
        q_mat = q_matrix(p.X, p.Y, p.s)
        w_mat = rot3(-p.sp) @ rot2(p.xp) @ rot1(p.yp)
        assert _angle(_matrix(ok.gcrf, ok.cirf, date), q_mat.T) < 1e-12
        assert _angle(_matrix(ok.cirf, ok.tirf, date), rot3(-p.era).T) < 3e-11
        # 1e-13: on a day ending in a leap second the pole's rates differ slightly,
        # Orekit spacing the days by 86401 s of TAI and this package by one UTC day.
        assert _angle(_matrix(ok.tirf, ok.itrf, date), w_mat.T) < 1e-13
        assert _angle(_matrix(ok.gcrf, ok.itrf, date), eo.gcrf_to_itrf(e)) < 3e-11


def test_frame_bias(ok: _Orekit) -> None:
    """The frame bias matches Orekit's EME2000."""
    from org.orekit.time import AbsoluteDate
    assert _angle(_matrix(ok.gcrf, ok.eme2000, AbsoluteDate.J2000_EPOCH), frames.bias()) < 1e-15


def test_two_days_under_earth_fixed_zonals(ok: _Orekit) -> None:
    """Zonals about the ITRF pole, propagated for two days across two UTC midnights:
    the rotation inside the compiled equations against Orekit's Holmes-Featherstone
    model in its ITRF."""
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.time import AbsoluteDate
    epoch = Epoch.from_utc(2026, 3, 1, 18)
    date = AbsoluteDate(2026, 3, 1, 18, 0, 0.0, ok.utc)
    hf = HolmesFeatherstoneAttractionModel(ok.itrf, orekit.zonal_field(EARTH, 6))
    r0, v0 = np.array([6778.0, 100.0, -50.0]), np.array([0.1, 4.7, 6.0])
    table = 2 * 86400.0
    ref = orekit.Reference(orekit.state(r0, v0, date, ok.gcrf, EARTH.mu), [hf])
    r_ref, v_ref = ref.propagate(date.shiftedBy(table))
    prop = Propagator([Gravity(EARTH.mu), EarthFixedZonals(6)], epoch=epoch, name="test_ef_zonal6")
    r, v = prop.propagate(0.0, r0, v0, table, rtol=1e-13, atol=1e-11)
    assert np.linalg.norm(r - r_ref) < 2e-6                   # km
    assert np.linalg.norm(v - v_ref) < 2e-9
