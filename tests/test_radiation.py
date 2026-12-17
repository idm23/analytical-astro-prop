"""Solar radiation pressure: the shadow's geometry, the lighting ratio, and the
compiled acceleration against the NumPy one, with its Jacobian."""

from collections.abc import Sequence

import numpy as np
import pytest

from analytical_astro_prop import radiation
from analytical_astro_prop.atmosphere import WGS84
from analytical_astro_prop.ephemerides import de440
from analytical_astro_prop.frames import EarthOrientation
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, number

pytestmark = pytest.mark.data

EPOCH = Epoch.from_utc(2026, 12, 1, 21)
SC = radiation.IsotropicRadiation(area=10.0, cr=1.5, mass=1000.0)


def _near_shadow(rng: np.random.Generator, sun: FloatArray, radius: float) -> FloatArray:
    """A point at ``radius`` near the edge of the Earth's shadow."""
    s = sun / np.linalg.norm(sun)
    n = np.cross(s, rng.normal(size=3))
    n /= np.linalg.norm(n)
    edge = np.arcsin(WGS84.a / radius)
    th = edge + rng.uniform(-0.02, 0.02)
    return radius * (-np.cos(th) * s + np.sin(th) * n)


def test_the_limb_of_a_sphere_and_of_the_ellipsoid() -> None:
    """The limb point is a tangent point, and for a sphere has its closed-form angle."""
    rng = np.random.default_rng(0)
    a, c = WGS84.a, WGS84.a * WGS84.g
    for _ in range(50):
        p = rng.normal(size=3) * 5000
        p *= rng.uniform(6500, 45000) / np.linalg.norm(p)
        s = rng.normal(size=3) * 1.5e8
        expected = np.arcsin(a / np.linalg.norm(p))
        assert radiation.limb_radius(list(p), list(s), a, a) == pytest.approx(expected, rel=1e-14)
        t = np.array(radiation.limb_point(list(p), list(s), a, c))
        scaled = t / np.array([a, a, c])
        normal = t / np.array([a * a, a * a, c * c])
        assert scaled @ scaled == pytest.approx(1.0, rel=1e-15)                 # on the ellipsoid
        assert normal @ (p - t) == pytest.approx(0.0, abs=1e-14 * np.linalg.norm(normal) * np.linalg.norm(p))  # tangent
        n = np.cross(p, s)
        assert n @ t == pytest.approx(0.0, abs=1e-14 * np.linalg.norm(n) * a)                 # in the plane
        # on the side of s
        w = np.cross(np.cross(p, s), p)
        assert w @ t > 0


def test_the_penumbra_overlap_to_round_off() -> None:
    """Orekit's overlap of two disks, at 50 digits, against ours in doubles: from a
    near body (the Earth from LEO) to a far one, and the Moon."""
    import mpmath
    mpmath.mp.dps = 50

    def orekit_ratio(sep: float, ro: float, rs: float) -> float:
        sep, ro, rs = mpmath.mpf(sep), mpmath.mpf(ro), mpmath.mpf(rs)
        a1 = (sep * sep - (ro * ro - rs * rs)) / (2 * sep)
        a2 = (sep * sep + (ro * ro - rs * rs)) / (2 * sep)
        p1 = rs * rs * mpmath.acos(a1 / rs) - a1 * mpmath.sqrt(rs * rs - a1 * a1)
        p2 = ro * ro * mpmath.acos(a2 / ro) - a2 * mpmath.sqrt(ro * ro - a2 * a2)
        return 1 - (p1 + p2) / (mpmath.pi * rs * rs)
    rng = np.random.default_rng(3)
    for ro in (1.2, 0.3, 0.0045, 0.0047, 0.004):
        rs = 0.00465
        for _ in range(200):
            sep = ro + rng.uniform(-1, 1) * rs * 0.9999999
            ours = number(radiation.masking_ratio(sep, ro, rs))
            if not 0.0 < ours < 1.0 or sep < abs(ro - rs) + 1e-12:
                continue
            assert ours == pytest.approx(float(orekit_ratio(sep, ro, rs)), abs=2e-15)


def test_the_lighting_ratio_across_the_shadow() -> None:
    """The lighting ratio falls from one to zero through the penumbra and back."""
    srp = radiation.SolarRadiationPressure(SC)
    eo = EarthOrientation()
    rotation = eo.gcrf_to_itrf(EPOCH)
    sun = de440().geocentric("sun", EPOCH)
    rng = np.random.default_rng(1)
    s = sun / np.linalg.norm(sun)
    n = np.cross(s, [0, 0, 1.0])
    n /= np.linalg.norm(n)

    def nu(r: FloatArray) -> float:
        return number(srp.lighting_ratio(list(r), list(rotation @ r), list(sun), list(rotation @ sun)))
    assert nu(7000 * s) == 1.0
    assert nu(-7000 * s) == 0.0
    # from the umbra into full light: non-decreasing, continuous
    th = np.linspace(np.arcsin(WGS84.a / 7000) - 0.01, np.arcsin(WGS84.a / 7000) + 0.01, 4001)
    vals = np.array([nu(7000 * (-np.cos(x) * s + np.sin(x) * n)) for x in th])
    assert vals[0] == 0.0 and vals[-1] == 1.0
    assert np.all(np.diff(vals) >= -1e-15)
    assert np.abs(np.diff(vals)).max() < 0.01
    assert 0.2 < np.mean((vals > 0) & (vals < 1)) < 0.8
    for _ in range(20):
        r = _near_shadow(rng, sun, 7000.0)
        assert 0.0 <= nu(r) <= 1.0


@pytest.mark.parametrize("occulting", [(), ("moon",)])
def test_compiled_srp_and_its_jacobian(occulting: Sequence[str]) -> None:
    """Compiled radiation pressure matches NumPy, and its Jacobian matches differences."""
    srp = radiation.SolarRadiationPressure(SC, occulting=occulting)
    prop = Propagator([srp], epoch=EPOCH, name=f"test_srp_{len(occulting)}")
    rng = np.random.default_rng(2)
    eph = de440()
    shaded = 0
    for t in (0.0, 5000.0, 2.7 * 86400):
        sun = eph.geocentric("sun", EPOCH + t)
        for k in range(8):
            u = rng.normal(size=3)
            if k < 6:
                r = _near_shadow(rng, sun, rng.uniform(6700, 42164))
            else:
                r = u / np.linalg.norm(u) * rng.uniform(6600, 50000)
            a = srp.acceleration(r, EPOCH + t)
            nu = srp.lighting(r, EPOCH + t)
            shaded += 0 < nu < 1
            assert prop.acceleration(t, r, np.zeros(3)) == pytest.approx(a, rel=1e-13, abs=1e-13 * np.linalg.norm(a))
            jac = prop.jacobian(t, r, np.zeros(3))[3:]
            assert np.all(jac[:, 3:] == 0)
            if nu == 0:
                assert np.all(jac == 0)
                continue
            fd = np.zeros((3, 3))
            for j in range(3):
                d = np.zeros(3)
                d[j] = 1e-4
                fd[:, j] = (srp.acceleration(r + d, EPOCH + t) - srp.acceleration(r - d, EPOCH + t)) / 2e-4
            noise = 1e-15 * np.linalg.norm(a) / 1e-4          # the differences' round-off
            assert jac[:, :3] == pytest.approx(fd, rel=1e-5, abs=1e-5 * np.abs(fd).max() + 10 * noise)
    assert shaded > 3
