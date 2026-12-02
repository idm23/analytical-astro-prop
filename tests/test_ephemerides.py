"""The JPL ephemeris: its file, TDB, chunk boundaries, and the bodies on a
propagator's graph against the NumPy evaluation."""

import numpy as np
import pytest

from analytical_astro_prop import ephemerides as E
from analytical_astro_prop.forces import Gravity
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import DAY, Epoch

pytestmark = pytest.mark.data

EPOCH = Epoch.from_utc(2026, 12, 1, 21)


@pytest.fixture(scope="module")
def eph():
    return E.de440()


def test_file(eph):
    assert eph.number == 440
    assert (eph.start_jd, eph.end_jd, eph.span) == (2447888.5, 2506352.5, 32.0)
    assert eph.au == 149597870.7
    assert eph.gm("earth") == pytest.approx(398600.435507, rel=1e-11)
    assert eph.gm("sun") == pytest.approx(1.32712440041279e11, rel=1e-13)
    assert eph.gm("earth") + eph.gm("moon") == pytest.approx(eph.gm("emb"), rel=1e-15)


def test_tdb(eph):
    for e in (EPOCH, Epoch.from_utc(1995, 4, 1), Epoch.from_utc(2140, 9, 9, 9)):
        assert E.tdb_offset(e) == pytest.approx(e.tdb_minus_tt(), abs=1e-15)    # the angle is ~500 rad by 2140
    for jd in (2451545.0, 2461010.5, 2447888.5 + 37 * 32 + 4):
        assert E.from_tdb(jd).tdb_seconds() == pytest.approx((jd - 2451545.0) * DAY, abs=1e-7)


def test_chunks_join(eph):
    """Each chunk holds the instants it is looked up for, lasts its nominal length in
    TDB, and meets the next one: the two polynomials agree at the shared end
    (to a few cm for the planets, a few mm for the Moon: the fit)."""
    for body, n, tol in (("moon", 12, 1e-5), ("sun", 3, 1e-4), ("emb", 3, 1e-4), ("mercury", 6, 1e-4),
                         ("mars", 2, 1e-4)):
        start, end, D, _ = eph.chunk(body, EPOCH)
        assert start <= EPOCH < end
        assert E.tdb_between(end, start) == pytest.approx(D, abs=1e-6)
        e = start
        for _ in range(n):
            _, end, _, C = eph.chunk(body, e)
            _, _, _, C_next = eph.chunk(body, end)
            at_end = C.sum(axis=1)                                     # u = 1
            at_start = C_next @ (-1.0) ** np.arange(C_next.shape[1])   # u = -1
            assert np.linalg.norm(at_end - at_start) < tol, (body, e)  # km
            e = end


class _Position:
    def __init__(self, eph, body):
        self.eph, self.body = eph, body

    def on_graph(self, model):
        return self.eph.on_graph(model, self.body)


@pytest.mark.parametrize("body", ["moon", "sun", "venus", "jupiter", "emb"])
def test_graph_positions_are_the_ephemeris(eph, body):
    prop = Propagator([_Position(eph, body)], epoch=EPOCH, name=f"test_position_{body}")
    for t in (0.0, 5000.0, 10730.0, 10732.0, 2.7 * DAY, 9.1 * DAY, -3.3 * DAY):
        p = eph.geocentric(body, EPOCH + t)
        assert prop.acceleration(t, [0.0, 0.0, 0.0]) == pytest.approx(p, rel=2e-16, abs=1e-12 * np.abs(p).max())


def test_segments_end_with_chunks(eph):
    prop = Propagator([E.ThirdBody("moon", eph)], epoch=EPOCH, name="test_third_moon")
    a, b = prop.segment(0.0)
    end = eph.chunk("moon", EPOCH)[1] - EPOCH          # 0h TDB on 2 December
    assert b == pytest.approx(end, abs=1e-9) and end < 3 * 3600
    assert prop.segment(end + 1.0)[0] == pytest.approx(end, abs=1e-9)


def test_third_bodies_compiled_and_stm():
    forces = [E.ThirdBody("sun"), E.ThirdBody("moon"), E.ThirdBody("jupiter")]
    prop = Propagator(forces, epoch=EPOCH, name="test_third_bodies")
    for t in (0.0, 5000.0, 2.7 * DAY):
        for r in ([20000.0, -30000.0, 10000.0], [6800.0, 0.0, 300.0]):
            a = sum(f.acceleration(r, EPOCH + t) for f in forces)
            assert prop.acceleration(t, r) == pytest.approx(a, rel=1e-11, abs=1e-11 * np.abs(a).max())
    geo = Propagator([Gravity(398600.4415)] + forces, epoch=EPOCH, name="test_geo_third_bodies")
    r0, v0, T = np.array([42164.0, 100.0, 0.0]), np.array([0.0, 3.07, 0.1]), 3 * DAY
    _, _, phi = geo.propagate(0.0, r0, v0, T, stm=True, rtol=1e-13, atol=1e-12)
    for j, h in enumerate([1e-2] * 3 + [1e-6] * 3):
        dx = np.zeros(6)
        dx[j] = h
        hi = np.concatenate(geo.propagate(0.0, r0 + dx[:3], v0 + dx[3:], T, rtol=1e-13, atol=1e-12))
        lo = np.concatenate(geo.propagate(0.0, r0 - dx[:3], v0 - dx[3:], T, rtol=1e-13, atol=1e-12))
        assert phi[:, j] == pytest.approx((hi - lo) / (2 * h), abs=1e-5 * np.abs(phi[:, j]).max())
