"""Time scales, Earth orientation and the GCRF -> ITRF rotation, against published
values (SOFA's test suite, the leap second table) and against each other (the
rotation in a propagator's graph against the direct one)."""

import math

import numpy as np
import pytest
import sympy as sp

from analytical_astro_prop import EARTH, Gravity, eop, frames
from analytical_astro_prop.forces import zonal
from analytical_astro_prop.propagation import Model, Propagator
from analytical_astro_prop.timescales import Epoch, tai_minus_utc

pytestmark = pytest.mark.data


def test_leap_seconds_and_calendar():
    assert tai_minus_utc(41317.0) == 10.0                      # 1972-01-01
    assert tai_minus_utc(57754.0) == 37.0                      # 2017-01-01
    assert tai_minus_utc(57753.999) == 36.0
    e = Epoch.from_utc(2026, 12, 2, 17, 49, 59.25)
    assert e.utc() == (2026, 12, 2, 17, 49, pytest.approx(59.25, abs=1e-9))
    assert Epoch.from_utc(2017, 1, 1) - Epoch.from_utc(2016, 12, 31) == 86401.0
    assert Epoch.j2000() - Epoch.from_utc(2000, 1, 1, 11, 58, 55.816) == pytest.approx(0, abs=1e-9)


def test_cip_series_and_era_match_sofa():
    """The values of SOFA's own tests (t_sofa_c.c): iauXy06, iauS06 and iauEra00."""
    X, Y, S = frames.cip_series()
    t = (53736.0 - 51544.5) / 36525.0                          # TT MJD 53736.0
    assert X(t) == pytest.approx(0.5791308486706010975e-3, abs=1e-14)
    assert Y(t) == pytest.approx(0.4020579816732958141e-4, abs=1e-14)
    x, y = 0.5791308486706011000e-3, 0.4020579816732961219e-4
    assert S(t) - x * y / 2 == pytest.approx(-0.1220032213076463117e-7, abs=1e-17)
    assert frames.era(54388.0) == pytest.approx(0.4022837240028158102, abs=1e-12)


def test_eop_interpolation_passes_through_the_days():
    T = eop.iers2010()
    i = int(np.searchsorted(T.mjd, 60000.0))
    for k in (i, i + 1):
        e = T.at(T.mjd[k])
        assert (e["xp"], e["yp"], e["dx"]) == pytest.approx((T.xp[k], T.yp[k], T.dx[k]), abs=1e-17)
    # the pole is C1 across a midnight: value and rate from both sides agree
    lo, hi = T.polynomials(i), T.polynomials(i + 1)
    for q in ("xp", "yp"):
        assert np.polynomial.polynomial.polyval(1.0, lo[q]) == pytest.approx(hi[q][0], abs=1e-17)
        assert np.polynomial.polynomial.polyval(1.0, np.polynomial.polynomial.polyder(lo[q])) == \
            pytest.approx(hi[q][1], abs=1e-17)


def test_rotation_is_orthonormal_and_turns_once_a_sidereal_day():
    e = Epoch.from_utc(2026, 6, 1, 3)
    M = frames.gcrf_to_itrf(e)
    assert M @ M.T == pytest.approx(np.eye(3), abs=1e-15)
    assert np.linalg.det(M) == pytest.approx(1.0, abs=1e-15)
    M2 = frames.gcrf_to_itrf(e + 86164.0989)                   # one turn of the ERA later
    assert np.linalg.norm(M2 @ M.T - np.eye(3)) < 1e-6


@pytest.mark.parametrize("start", [(2026, 11, 3, 17, 25, 3.25), (2016, 12, 31, 12, 0, 0.0),
                                   (1995, 6, 1, 0, 0, 0.0)])
def test_graph_rotation_matches_the_direct_one(start):
    """The rotation as a propagator records it (Chebyshev series over UTC days, the
    ERA from its start of day) against the direct series, over 2.5 days (across a leap
    second for 2016-12-31)."""
    epoch = Epoch.from_utc(*start)
    eo = frames.EarthOrientation()
    prop = Propagator([], epoch=epoch)
    m = prop.model
    M = eo.on_graph(m)
    ids = [M[i][j] for i in range(3) for j in range(3)]
    for t in np.linspace(0, 2.5 * 86400, 23):
        vals = dict(zip(m.params, m.values(*prop.segment(t))), t=t)
        got = np.array(m.graph.evaluate(ids, vals), dtype=float).reshape(3, 3)
        assert np.linalg.norm(got @ eo.gcrf_to_itrf(epoch + t).T - np.eye(3)) < 1e-12


class EarthFixedZonals:
    """Zonal harmonics about the ITRF pole: ``a = M^T a_zonal(M r)``."""

    def __init__(self, degree):
        self.gravity = Gravity.of(EARTH, degree=degree)
        self.orientation = frames.EarthOrientation()

    def on_graph(self, model):
        g = model.graph
        M = self.orientation.on_graph(model)
        rf = [frames._dot(g, M[i], model.r) for i in range(3)]
        X = sp.symbols("_X _Y _Z", real=True)
        a = zonal(sp.Matrix(X), self.gravity.mu, self.gravity.radius, self.gravity.J)
        af = [g.from_sympy(c, symbols=dict(zip(X, rf))) for c in a]
        return [frames._dot(g, [M[0][i], M[1][i], M[2][i]], af) for i in range(3)]


def test_stm_across_days_matches_finite_differences():
    """Two days in LEO under Earth-fixed zonals, across two UTC midnights (three
    segments): the STM chained over the segments against central differences."""
    epoch = Epoch.from_utc(2026, 3, 1, 18)
    prop = Propagator([Gravity(EARTH.mu), EarthFixedZonals(4)], epoch=epoch, name="test_ef_zonal4")
    r0, v0 = np.array([6778.0, 100.0, -50.0]), np.array([0.1, 4.7, 6.0])
    T = 2 * 86400.0
    _, _, phi = prop.propagate(0.0, r0, v0, T, stm=True, rtol=1e-13, atol=1e-11)
    x0 = np.concatenate([r0, v0])
    fd = np.zeros((6, 6))
    for j in range(6):
        h = 1e-3 if j < 3 else 1e-6
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h
        xm[j] -= h
        fd[:, j] = (np.concatenate(prop.propagate(0.0, xp[:3], xp[3:], T, rtol=1e-13, atol=1e-11))
                    - np.concatenate(prop.propagate(0.0, xm[:3], xm[3:], T, rtol=1e-13, atol=1e-11))) / (2 * h)
    assert np.abs(phi - fd).max() < 1e-5 * np.abs(phi).max()
