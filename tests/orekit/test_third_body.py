"""The JPL ephemeris and third-body attraction against Orekit: the bodies'
positions and GMs from the same DE440 file, the acceleration, and propagations
with the state transition matrix (GEO under the Sun and Moon; LEO in the EIGEN-6S
field with the Sun and Moon), across UTC midnights and ephemeris chunks.

Positions agree to round-off (1e-15 of the vectors summed: 0.2 um for the Moon,
0.1 mm for the Sun at 1 AU), the GMs to the last bit.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from analytical_astro_prop import ephemerides, gravity, orekit
from analytical_astro_prop.forces import Gravity
from analytical_astro_prop.propagation import Force, Propagator
from analytical_astro_prop.timescales import DAY, Epoch
from analytical_astro_prop.types import FloatArray

if TYPE_CHECKING:
    from org.orekit.bodies import CelestialBody
    from org.orekit.forces import ForceModel
    from org.orekit.frames import Frame

pytestmark = pytest.mark.orekit

GETTERS = {"sun": "getSun", "moon": "getMoon", "mercury": "getMercury", "venus": "getVenus",
           "mars": "getMars", "jupiter": "getJupiter", "saturn": "getSaturn", "uranus": "getUranus",
           "neptune": "getNeptune", "pluto": "getPluto", "emb": "getEarthMoonBarycenter"}


@dataclass(frozen=True)
class _Orekit:
    gcrf: "Frame"
    itrf: "Frame"
    bodies: dict[str, "CelestialBody"]


@pytest.fixture(scope="module")
def ok(jvm: None) -> _Orekit:
    """Orekit's celestial bodies and frames."""
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import IERSConventions
    return _Orekit(
        gcrf=FramesFactory.getGCRF(),
        itrf=FramesFactory.getITRF(IERSConventions.IERS_2010, True),
        bodies={b: getattr(CelestialBodyFactory, g)() for b, g in GETTERS.items()},
    )


def test_gravitational_parameters(ok: _Orekit) -> None:
    """The ephemeris's gravitational parameters are the ones Orekit reads."""
    eph = ephemerides.de440()
    for b, body in ok.bodies.items():
        assert eph.gm(b) * 1e9 == pytest.approx(body.getGM(), rel=1e-15), b


def test_positions(ok: _Orekit) -> None:
    """At random instants over the whole file, 1990 to 2149."""
    eph = ephemerides.de440()
    rng = np.random.default_rng(0)
    for _ in range(100):
        e = Epoch.tai(int(rng.uniform(47893, 106300)), rng.uniform(0, DAY))
        d = orekit.date(e)
        for b, body in ok.bodies.items():
            ref = orekit.array(body.getPosition(d, ok.gcrf)) * 1e-3
            # the round-off of the sums taken: of barycentric vectors (~1e8 km) but for the Moon
            scale = np.linalg.norm(ref) + (0.0 if b in ("moon", "emb") else 2 * np.linalg.norm(eph.earth(e)))
            assert np.linalg.norm(eph.geocentric(b, e) - ref) < 1e-15 * scale, (b, e)


def test_acceleration(ok: _Orekit) -> None:
    """Third-body accelerations match Orekit's."""
    from org.orekit.forces.gravity import ThirdBodyAttraction
    rng = np.random.default_rng(1)
    for b in ("sun", "moon", "venus", "jupiter"):
        force = ephemerides.ThirdBody(b)
        ref_force = ThirdBodyAttraction(ok.bodies[b])
        for _ in range(20):
            e = Epoch.tai(int(rng.uniform(55000, 62000)), rng.uniform(0, DAY))
            u = rng.normal(size=3)
            r = u / np.linalg.norm(u) * rng.uniform(6600, 45000)
            s = orekit.state(r, [0.0, 0.0, 7.0], orekit.date(e), ok.gcrf, 398600.4415)
            ref = orekit.acceleration(ref_force, s)
            a = force.acceleration(r, e)
            s = ephemerides.de440().geocentric(b, e)
            # a difference of two terms of mu / |s|^2 each: round-off relative to those
            assert np.abs(a - ref).max() < 1e-15 * force.mu / (s @ s) + 1e-13 * np.abs(ref).max(), (b, e)


def _compare(ok: _Orekit, forces: Sequence[Force], ref_forces: Sequence["ForceModel"], r0: FloatArray, v0: FloatArray,
             epoch: Epoch, duration: float, mu: float, name: str) -> tuple[float, float, float]:
    d = orekit.date(epoch)
    ref = orekit.Reference(orekit.state(r0, v0, d, ok.gcrf, mu), ref_forces, rtol=1e-14, atol_m=1e-9, stm=True)
    r_ref, v_ref, phi_ref = ref.propagate_with_stm(d.shiftedBy(duration))
    prop = Propagator(forces, epoch=epoch, name=name)
    r, v, phi = prop.propagate(0.0, r0, v0, duration, stm=True, rtol=1e-14, atol=1e-13)
    return np.linalg.norm(r - r_ref), np.linalg.norm(v - v_ref), np.abs(phi - phi_ref).max() / np.abs(phi_ref).max()


def test_geo_under_the_sun_and_moon(ok: _Orekit) -> None:
    """Five days of GEO (two Moon chunks, five UTC midnights)."""
    from org.orekit.forces.gravity import ThirdBodyAttraction
    mu = 398600.4415
    epoch = Epoch.from_utc(2026, 11, 29, 21)
    dr, dv, dphi = _compare(ok, [Gravity(mu), ephemerides.ThirdBody("sun"), ephemerides.ThirdBody("moon")],
                            [ThirdBodyAttraction(ok.bodies[b]) for b in ("sun", "moon")],
                            np.array([42164.0, 100.0, 0.0]), np.array([0.0, 3.0747, 0.05]), epoch, 5 * DAY, mu,
                            "test_geo_sun_moon")
    assert dr < 1e-7 and dv < 1e-11 and dphi < 1e-10, (dr, dv, dphi)


def test_leo_in_the_field_with_the_sun_and_moon(ok: _Orekit) -> None:
    """Six hours of LEO across a UTC midnight and the 0h TDB end of a Moon chunk."""
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel, ThirdBodyAttraction
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    field = gravity.eigen6s(12)
    epoch = Epoch.from_utc(2026, 12, 1, 21)
    hf = HolmesFeatherstoneAttractionModel(ok.itrf, GravityFieldFactory.getNormalizedProvider(12, 12))
    forces = [gravity.GravityField(field), ephemerides.ThirdBody("sun"), ephemerides.ThirdBody("moon")]
    dr, dv, dphi = _compare(ok, forces,
                            [hf] + [ThirdBodyAttraction(ok.bodies[b]) for b in ("sun", "moon")],
                            np.array([6778.0, 100.0, -50.0]), np.array([0.1, 4.7, 6.0]), epoch, 6 * 3600.0,
                            field.mu, "test_leo_eigen12_sun_moon")
    assert dr < 1e-8 and dv < 1e-11 and dphi < 1e-9, (dr, dv, dphi)
