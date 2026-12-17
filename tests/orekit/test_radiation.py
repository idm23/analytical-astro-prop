"""Solar radiation pressure against Orekit: the lighting ratio near the edges of the
Earth's shadow and of the Moon's (at the total solar eclipse of 8 April 2024, and at
the partial lunar eclipse of 18 September 2024, where the two shadows meet and the
mutual correction applies), the acceleration, a day of LEO through 15 eclipses, and
a high orbit through the Moon's penumbra, with the state transition matrix.

The angles agree to round-off. The lighting ratio agrees with Orekit's formula
evaluated in 50 digits to 1e-11 (the angles' round-off), and with Orekit's own
doubles to 1e-9, the cancellation in its penumbra formula near the Earth. The orbits
agree to 0.06 mm over the day.

The Earth's limb is on the WGS84 ellipsoid, in the plane of the spacecraft, the
Earth's centre and the Sun, as Orekit's ``OccultationEngine`` takes it.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from analytical_astro_prop import gravity, orekit, radiation
from analytical_astro_prop.atmosphere import WGS84
from analytical_astro_prop.ephemerides import ThirdBody, de440
from analytical_astro_prop.forces import Gravity
from analytical_astro_prop.frames import EarthOrientation
from analytical_astro_prop.propagation import Force, Propagator
from analytical_astro_prop.timescales import DAY, Epoch
from analytical_astro_prop.types import FloatArray, number

if TYPE_CHECKING:
    from org.orekit.bodies import CelestialBody, OneAxisEllipsoid
    from org.orekit.forces import ForceModel
    from org.orekit.forces.radiation import SolarRadiationPressure
    from org.orekit.frames import Frame

pytestmark = pytest.mark.orekit

ECLIPSE = Epoch.from_utc(2024, 4, 8, 18, 18)          # total solar eclipse
LUNAR = Epoch.from_utc(2024, 9, 18, 2, 44)             # partial lunar eclipse
EPOCH = Epoch.from_utc(2026, 12, 1, 21)
AREA, CR, MASS = 10.0, 1.5, 1000.0          # Orekit's default mass is 1000 kg


@dataclass(frozen=True)
class _Orekit:
    itrf: "Frame"
    gcrf: "Frame"
    earth: "OneAxisEllipsoid"
    sun: "CelestialBody"
    moon: "CelestialBody"


@pytest.fixture(scope="module")
def ok(jvm: None) -> _Orekit:
    """Orekit's Sun, frames and Earth shape."""
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import Constants, IERSConventions
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    return _Orekit(
        itrf=itrf,
        gcrf=FramesFactory.getGCRF(),
        earth=OneAxisEllipsoid(Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf),
        sun=CelestialBodyFactory.getSun(),
        moon=CelestialBodyFactory.getMoon(),
    )


def _srp(ok: _Orekit, moon: bool) -> "SolarRadiationPressure":
    from org.orekit.forces.radiation import IsotropicRadiationSingleCoefficient, SolarRadiationPressure
    from org.orekit.utils import Constants
    f = SolarRadiationPressure(ok.sun, ok.earth, IsotropicRadiationSingleCoefficient(AREA, CR))
    if moon:
        f.addOccultingBody(ok.moon, Constants.MOON_EQUATORIAL_RADIUS)
    return f


def _points(rng: np.random.Generator, epoch: Epoch, n: int) -> list[FloatArray]:
    """Points near the edges of the Earth's shadow, and of the Moon's from the Moon
    to beyond the Earth."""
    eph = de440()
    sun, moon = eph.geocentric("sun", epoch), eph.geocentric("moon", epoch)
    s = sun / np.linalg.norm(sun)
    u = (moon - sun) / np.linalg.norm(moon - sun)
    out = []
    while len(out) < n:
        k = len(out) % 2
        q = np.cross(s if k == 0 else u, rng.normal(size=3))
        q /= np.linalg.norm(q)
        if k == 0:
            rad = rng.uniform(6600, 45000)
            th = np.arcsin(WGS84.a / rad) + rng.uniform(-0.03, 0.03) * 6600 / rad
            p = rad * (-np.cos(th) * s + np.sin(th) * q)
        else:
            dist = rng.uniform(1e4, 4.0e5)
            d_moon_sun = np.linalg.norm(moon - sun)
            penumbra = radiation.MOON_RADIUS + dist * (radiation.SUN_RADIUS + radiation.MOON_RADIUS) / d_moon_sun
            p = moon + dist * u + rng.uniform(0, 1.3 * penumbra) * q
        if np.linalg.norm(p) > 6450 and np.linalg.norm(p - moon) > 1800:
            out.append(p)
    return out


def _masking_ratio_50_digits(sep: float, ro: float, rs: float) -> float:
    """Orekit's ``maskingRatio`` in 50-digit arithmetic."""
    import mpmath
    with mpmath.workdps(50):
        if sep - ro + rs <= radiation.ANGULAR_MARGIN:
            return 0.0
        if sep - ro - rs >= -radiation.ANGULAR_MARGIN:
            return 1.0
        sep, ro, rs = mpmath.mpf(sep), mpmath.mpf(ro), mpmath.mpf(rs)
        a1 = (sep * sep - (ro * ro - rs * rs)) / (2 * sep)
        a2 = (sep * sep + (ro * ro - rs * rs)) / (2 * sep)
        p1 = rs * rs * mpmath.acos(a1 / rs) - a1 * mpmath.sqrt(rs * rs - a1 * a1)
        p2 = ro * ro * mpmath.acos(a2 / ro) - a2 * mpmath.sqrt(ro * ro - a2 * a2)
        return float(1 - (p1 + p2) / (mpmath.pi * rs * rs))


@pytest.mark.parametrize("moon", [False, True])
@pytest.mark.parametrize("epoch", [ECLIPSE, LUNAR], ids=["solar_eclipse", "lunar_eclipse"])
def test_the_lighting_ratio_and_the_acceleration(ok: _Orekit, moon: bool, epoch: Epoch) -> None:
    """Near the edges of the shadows: at the solar eclipse, the Moon's shadow on the
    Earth; at the lunar eclipse, behind the Moon in the Earth's penumbra, where both
    bodies cover part of the Sun."""
    srp = radiation.SolarRadiationPressure(radiation.IsotropicRadiation(AREA, CR, MASS),
                                           occulting=("moon",) if moon else ())
    ref = _srp(ok, moon)
    d = orekit.date(epoch)
    rng = np.random.default_rng(int(moon))
    eo = EarthOrientation()
    partial = mutual = 0
    for r in _points(rng, epoch, 400):
        s = orekit.state(r, np.array([0.0, 0.0, 1.0]), d, ok.gcrf, 398600.4415)
        nu = srp.lighting(r, epoch, eo)
        sun, rotation, bodies = srp.positions(epoch, eo)
        angles = srp._engines(list(r), list(rotation @ r), list(sun), list(rotation @ sun), [list(b) for b in bodies])
        for engine, ours in zip(ref.getOccultingBodies(), angles, strict=True):
            # (with the spacecraft between the body and the Sun, in full light, the
            # two tangent points of the limb are near equally far from the Sun, and
            # Orekit may take the other one: see radiation.limb_point)
            a = engine.angles(s)
            if a.getSeparation() < np.pi / 2:
                assert np.array(ours, float) == pytest.approx(
                    [a.getSeparation(), a.getLimbRadius(), a.getOccultedApparentRadius()], rel=1e-14, abs=5e-14)
        if not moon:
            # Orekit's formula at 50 digits on Orekit's angles: ours agrees to the
            # angles' round-off, Orekit's in doubles to its cancellation (up to 1e-9
            # near the Earth: see radiation._overlap_ratio)
            a = ref.getOccultingBodies().get(0).angles(s)
            exact = _masking_ratio_50_digits(a.getSeparation(), a.getLimbRadius(), a.getOccultedApparentRadius())
            assert nu == pytest.approx(exact, abs=1e-11)          # 5e-14 rad x 137 / rad
        assert nu == pytest.approx(ref.getLightingRatio(s), abs=1e-9)
        a = srp.acceleration(r, epoch, eo)
        full = np.linalg.norm(srp.acceleration_from(list(r), list(sun), 1.0))
        assert a == pytest.approx(orekit.acceleration(ref, s), rel=1e-13, abs=1e-9 * full)
        partial += 0 < nu < 1
        if moon:
            mutual += all(0 < number(radiation.masking_ratio(*a)) < 1 for a in angles)
    assert partial > 60
    if moon and epoch is LUNAR:
        assert mutual > 10


def _compare(ok: _Orekit, forces: Sequence[Force], ref_forces: Sequence["ForceModel"], epoch: Epoch, r0: FloatArray,
             v0: FloatArray, t1: float, mu: float, steps: tuple[float, float] = (1e-4, 1e-7),
             *, name: str) -> tuple[list[float], FloatArray, FloatArray, float, float]:
    prop = Propagator(forces, epoch=epoch, name=name)
    r, v, phi, kinks = prop.propagate(0.0, r0, v0, t1, stm=True, events=True, rtol=1e-13, atol=1e-13)
    d = orekit.date(epoch)
    ref = orekit.Reference(orekit.state(r0, v0, d, ok.gcrf, mu), ref_forces, rtol=1e-14, atol_m=1e-9, stm=True)
    for t in kinks:
        ref.propagate(d.shiftedBy(float(t)))
    r_ref, v_ref, phi_ref = ref.propagate_with_stm(d.shiftedBy(float(t1)))
    # our state transition matrix by central differences of our propagation
    x0 = np.concatenate([r0, v0])
    fd = np.zeros((6, 6))
    for j in range(6):
        dx = np.zeros(6)
        dx[j] = steps[0] if j < 3 else steps[1]
        hi = np.concatenate(prop.propagate(0.0, (x0 + dx)[:3], (x0 + dx)[3:], t1, rtol=1e-13, atol=1e-13))
        lo = np.concatenate(prop.propagate(0.0, (x0 - dx)[:3], (x0 - dx)[3:], t1, rtol=1e-13, atol=1e-13))
        fd[:, j] = (hi - lo) / (2 * dx[j])
    scale = np.abs(phi).max()
    return kinks, r - r_ref, v - v_ref, np.abs(phi - phi_ref).max() / scale, np.abs(phi - fd).max() / scale


def test_a_day_of_leo_through_its_eclipses(ok: _Orekit) -> None:
    """A day at 700 km in EIGEN-6S 8 x 8 with radiation pressure, a polar orbit whose
    plane holds the Sun: 15 passes through the Earth's shadow, a restart at each edge
    of the umbra and the penumbra.

    Stopped at those edges, Orekit's orbit converges to ours (left to its own
    eclipse events, it stays 10 to 30 cm away at any tolerance). Its state transition
    matrix does not: it drifts from ours after each eclipse, to 1.4e-5 over the day,
    though the accelerations' Jacobians agree to 1e-10 and without eclipses the
    matrices agree to 7e-12. Ours agrees with central differences of our
    propagation to their accuracy (1.5e-7), so it is checked against those, and
    Orekit's to its drift."""
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    field = gravity.eigen6s(8)
    s = de440().geocentric("sun", EPOCH)
    s /= np.linalg.norm(s)
    h = np.cross(s, [0.0, 0.0, 1.0])
    h /= np.linalg.norm(h)
    r0 = 7078.0 * s
    v0 = 7.5045 * np.cross(h, s)
    kinks, dr, dv, dphi, dfd = _compare(
        ok,
        [gravity.GravityField(field), radiation.SolarRadiationPressure(radiation.IsotropicRadiation(AREA, CR, MASS))],
        [HolmesFeatherstoneAttractionModel(ok.itrf, GravityFieldFactory.getNormalizedProvider(8, 8)),
         _srp(ok, False)],
        EPOCH, r0, v0, DAY, field.mu, name="test_leo_srp")
    assert len(kinks) >= 4 * 14
    assert np.linalg.norm(dr) < 5e-7                 # 0.5 mm (0.06 mm seen)
    assert np.linalg.norm(dv) < 5e-10
    assert dfd < 1e-6
    assert dphi < 5e-5


def test_a_high_orbit_through_the_moons_shadow(ok: _Orekit) -> None:
    """An orbit at the GEO radius that meets the axis of the Moon's shadow at the
    eclipse, under the Sun, the Moon and radiation pressure shadowed by both, from an
    hour and a half before to an hour and a half after."""
    from org.orekit.forces.gravity import ThirdBodyAttraction
    eph = de440()
    sun, moon = eph.geocentric("sun", ECLIPSE), eph.geocentric("moon", ECLIPSE)
    u = (moon - sun) / np.linalg.norm(moon - sun)
    rad = 42164.0
    b = moon @ u
    lam = -b - np.sqrt(b * b - (moon @ moon - rad * rad))
    p = moon + lam * u                              # where the axis crosses the GEO radius
    mu = 398600.4415
    n = np.sqrt(mu / rad ** 3)
    h = np.cross(p, [0.0, 0.0, 1.0])
    h /= np.linalg.norm(h)
    w = np.cross(h, p / rad)
    t0 = -5400.0
    r0 = rad * (np.cos(n * t0) * p / rad + np.sin(n * t0) * w)
    v0 = rad * n * (-np.sin(n * t0) * p / rad + np.cos(n * t0) * w)
    start = ECLIPSE + t0
    srp = radiation.SolarRadiationPressure(radiation.IsotropicRadiation(AREA, CR, MASS), occulting=("moon",))
    seen = [srp.lighting(r0, start), srp.lighting(p, ECLIPSE)]
    assert seen[0] == 1.0 and seen[1] < 0.9
    kinks, dr, dv, dphi, dfd = _compare(
        ok, [Gravity(mu), srp, ThirdBody("sun"), ThirdBody("moon")],
        [_srp(ok, True), ThirdBodyAttraction(ok.sun), ThirdBodyAttraction(ok.moon)],
        start, r0, v0, 10800.0, mu, steps=(1e-3, 1e-6), name="test_geo_srp_moon")
    assert len(kinks) >= 2
    assert np.linalg.norm(dr) < 1e-6
    assert np.linalg.norm(dv) < 1e-9
    assert dfd < 1e-6
    assert dphi < 1e-9
