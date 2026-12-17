"""Relativity: the compiled terms against the NumPy ones, with their Jacobians, the
Sun's velocity, and the de Sitter term's precession."""

import math

import numpy as np
import pytest

from analytical_astro_prop import relativity
from analytical_astro_prop.ephemerides import de440
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import DAY, Epoch
from analytical_astro_prop.types import FloatArray

pytestmark = pytest.mark.data

EPOCH = Epoch.from_utc(2026, 12, 1, 21)
MU = 398600.4415


def test_the_suns_velocity() -> None:
    """The derivative of the ephemeris's position: against central differences."""
    eph = de440()
    rng = np.random.default_rng(0)
    for _ in range(20):
        e = Epoch.tai(int(rng.uniform(48000, 106000)), rng.uniform(0, DAY))
        for body in ("sun", "moon", "emb", "jupiter"):
            h = 10.0
            p = [eph.geocentric(body, e + k * h) for k in (-2, -1, 1, 2)]
            fd = (8 * (p[2] - p[1]) - (p[3] - p[0])) / (12 * h)
            v = eph.geocentric_velocity(body, e)
            scale = 1e-15 * np.linalg.norm(eph.earth(e) if body != "moon" else p[0]) / h
            assert np.abs(v - fd).max() < 2e-12 * np.linalg.norm(v) + 10 * scale, (body, e)


def test_the_geodesic_precession() -> None:
    """The de Sitter term is ``2 Omega x v``: over a year ``Omega`` averages 19.2
    mas/yr about the ecliptic's pole."""
    eph = de440()
    ds = relativity.DeSitter()
    omega = np.zeros(3)
    for k in range(365):
        e = EPOCH + k * DAY
        s, sv = eph.geocentric("sun", e), eph.geocentric_velocity("sun", e)
        w = 1.5 * ds.mu_sun / (relativity.C ** 2 * np.linalg.norm(s) ** 3) * np.cross(s, sv)
        v = np.array([1.0, -2.0, 3.0])
        assert ds.acceleration(v, e) == pytest.approx(2 * np.cross(w, v), rel=1e-14)
        omega += w / 365
    mas_per_year = math.degrees(np.linalg.norm(omega)) * 3600e3 * 365.25 * DAY
    assert mas_per_year == pytest.approx(19.2, abs=0.05)
    eps = math.radians(23.439279)
    pole = np.array([0.0, -math.sin(eps), math.cos(eps)])
    assert math.acos(omega @ pole / np.linalg.norm(omega)) < 1e-4


@pytest.mark.parametrize("orekit_frame", [False, True])
def test_compiled_relativity_and_its_jacobian(orekit_frame: bool) -> None:
    """Compiled relativistic terms match NumPy, and their Jacobian matches differences."""
    terms = [relativity.Schwarzschild(MU), relativity.LenseThirring(MU), relativity.DeSitter(orekit_frame=orekit_frame)]
    prop = Propagator(terms, epoch=EPOCH, name=f"test_relativity_{int(orekit_frame)}")

    def numpy(t: float, x: FloatArray) -> FloatArray:
        e = EPOCH + t
        return (terms[0].acceleration(x[:3], x[3:]) + terms[1].acceleration(x[:3], x[3:], e)
                + terms[2].acceleration(x[3:], e))
    rng = np.random.default_rng(1)
    for t in (0.0, 5000.0, 2.7 * DAY):
        for _ in range(4):
            u = rng.normal(size=3)
            x = np.concatenate([u / np.linalg.norm(u) * rng.uniform(6600, 45000), rng.normal(size=3) * 5])
            a = numpy(t, x)
            assert prop.acceleration(t, x[:3], x[3:]) == pytest.approx(a, rel=1e-14, abs=1e-14 * np.abs(a).max())
            jac = prop.jacobian(t, x[:3], x[3:])[3:]
            fd = np.zeros((3, 6))
            for j in range(6):
                h = 1e-3 if j < 3 else 1e-5
                d = np.zeros(6)
                d[j] = h
                fd[:, j] = (numpy(t, x + d) - numpy(t, x - d)) / (2 * h)
            assert pytest.approx(fd, rel=1e-7, abs=1e-8 * np.abs(fd).max()) == jac
