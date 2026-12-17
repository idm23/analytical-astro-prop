"""Drag against Orekit: geodetic coordinates, the co-rotating air, the simple
exponential and Harris-Priester densities, the drag acceleration, and a day of LEO
with the state transition matrix.

Geodetic coordinates and densities agree to round-off. The air's velocity agrees
to 3e-9: ours is the exact rate of the GCRF-ITRF rotation used, Orekit's
``Omega (1 - LOD / 86400)`` from the IERS LOD column. With Orekit's air velocity
the drag agrees to round-off, with ours to 3e-10.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from analytical_astro_prop import atmosphere, gravity, orekit
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import DAY, Epoch
from analytical_astro_prop.types import FloatArray

if TYPE_CHECKING:
    from org.orekit.bodies import OneAxisEllipsoid
    from org.orekit.frames import Frame
    from org.orekit.models.earth.atmosphere import Atmosphere as OrekitAtmosphere

pytestmark = pytest.mark.orekit

EPOCH = Epoch.from_utc(2026, 12, 1, 21)


@dataclass(frozen=True)
class _Orekit:
    itrf: "Frame"
    gcrf: "Frame"
    earth: "OneAxisEllipsoid"
    models: dict[str, tuple[atmosphere.Atmosphere, "OrekitAtmosphere"]]


@pytest.fixture(scope="module")
def ok(jvm: None) -> _Orekit:
    """Orekit's frames, Sun, ellipsoid and the atmosphere models paired with ours."""
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.frames import FramesFactory
    from org.orekit.models.earth.atmosphere import HarrisPriester, SimpleExponentialAtmosphere
    from org.orekit.utils import Constants, IERSConventions
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf)
    return _Orekit(
        itrf=itrf,
        gcrf=FramesFactory.getGCRF(),
        earth=earth,
        models={"exponential": (atmosphere.SimpleExponential(3.0e-12, 400.0, 60.0),
                                SimpleExponentialAtmosphere(earth, 3.0e-12, 400e3, 60e3)),
                "harris_priester": (atmosphere.HarrisPriester(),
                                    HarrisPriester(CelestialBodyFactory.getSun(), earth))},
    )


def _leo(rng: np.random.Generator) -> tuple[FloatArray, FloatArray]:
    u = rng.normal(size=3)
    r = u / np.linalg.norm(u) * rng.uniform(6550, 7300)
    v = np.cross([0, 0, 1.0], r)
    return r, v / np.linalg.norm(v) * 7.6 + rng.normal(size=3) * 0.1


def test_geodetic(ok: _Orekit) -> None:
    """Latitude, longitude and height match Orekit's ellipsoid."""
    rng = np.random.default_rng(0)
    d = orekit.date(EPOCH)
    for _ in range(300):
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(6500, 45000)
        gp = ok.earth.transform(orekit.vector(r * 1e3), ok.itrf, d)
        lat, lon, h = atmosphere.WGS84.geodetic(*r)
        assert lat == pytest.approx(gp.getLatitude(), abs=1e-15)
        assert lon == pytest.approx(gp.getLongitude(), abs=1e-15)
        assert h == pytest.approx(gp.getAltitude() * 1e-3, abs=1e-10)


def test_air_velocity(ok: _Orekit) -> None:
    """The air's velocity matches the one Orekit's atmosphere gives."""
    atm = ok.models["exponential"][1]
    rng = np.random.default_rng(1)
    for _ in range(20):
        e = Epoch.tai(int(rng.uniform(55000, 61000)), rng.uniform(0, DAY))
        r, _ = _leo(rng)
        ref = orekit.array(atm.getVelocity(orekit.date(e), orekit.vector(r * 1e3), ok.gcrf)) * 1e-3
        assert np.linalg.norm(atmosphere.air_velocity(r, e) - ref) < 1e-8 * np.linalg.norm(ref)


@pytest.mark.parametrize("name", ["exponential", "harris_priester"])
def test_density_and_drag(ok: _Orekit, name: str) -> None:
    """Density and drag acceleration match Orekit's for each density model."""
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    ours, ref = ok.models[name]
    drag = atmosphere.Drag(ours, atmosphere.IsotropicDrag(10.0, 2.2, 1000.0))
    ref_drag = DragForce(ref, IsotropicDrag(10.0, 2.2))
    rng = np.random.default_rng(2)
    for _ in range(40):
        e = EPOCH + rng.uniform(-30, 30) * DAY
        d = orekit.date(e)
        r, v = _leo(rng)
        rho = ref.getDensity(d, orekit.vector(r * 1e3), ok.gcrf)
        assert drag.density(r, e) == pytest.approx(rho, rel=1e-13)
        a_ref = orekit.acceleration(ref_drag, orekit.state(r, v, d, ok.gcrf, 398600.4415))
        v_air = orekit.array(ref.getVelocity(d, orekit.vector(r * 1e3), ok.gcrf)) * 1e-3
        assert drag.acceleration(r, v, e, v_air=v_air) == pytest.approx(a_ref, rel=3e-13,
                                                                        abs=3e-13 * np.abs(a_ref).max())
        assert np.abs(drag.acceleration(r, v, e) - a_ref).max() < 3e-10 * np.abs(a_ref).max()


@pytest.mark.parametrize("name", ["exponential", "harris_priester"])
def test_a_day_of_leo_with_drag(ok: _Orekit, name: str) -> None:
    """A day at 350 km in EIGEN-6S 8 x 8 with drag, with the state transition matrix.

    Orekit takes the density's gradient exactly (by default it uses 1 m forward
    differences, which leaves its STM 1e-7 off). Harris-Priester's table has kinks,
    where the rates are continuous but not smooth: we restart at each, stepping to
    it. Orekit, which would integrate across them (27 cm off after a day, still
    moving at its tightest tolerance), is stopped at our kink times. Its STM is not
    error-controlled across those restarts (it moves by 1e-6 between tolerances,
    ours by 1e-11), so there it is compared at that level."""
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    ours, ref = ok.models[name]
    field = gravity.eigen6s(8)
    d = orekit.date(EPOCH)
    r0, v0 = np.array([6728.0, 100.0, -50.0]), np.array([0.1, 4.75, 6.05])
    drag = atmosphere.Drag(ours, atmosphere.IsotropicDrag(10.0, 2.2, 1000.0))
    prop = Propagator([gravity.GravityField(field), drag], epoch=EPOCH, name=f"test_leo_drag_{name}")
    r, v, phi, kinks = prop.propagate(0.0, r0, v0, DAY, stm=True, events=True, rtol=1e-14, atol=1e-13)
    assert (len(kinks) > 100) == (name == "harris_priester")
    ref_forces = [HolmesFeatherstoneAttractionModel(ok.itrf, GravityFieldFactory.getNormalizedProvider(8, 8)),
                  DragForce(ref, IsotropicDrag(10.0, 2.2), False)]
    ref_prop = orekit.Reference(orekit.state(r0, v0, d, ok.gcrf, field.mu), ref_forces, rtol=1e-14, atol_m=1e-9,
                                stm=True)
    for t in kinks:
        ref_prop.propagate(d.shiftedBy(t))
    r_ref, v_ref, phi_ref = ref_prop.propagate_with_stm(d.shiftedBy(DAY))
    assert np.linalg.norm(r - r_ref) < 5e-5           # 50 um (drag moves it 100-200 km)
    assert np.linalg.norm(v - v_ref) < 5e-8
    assert np.abs(phi - phi_ref).max() < (2e-6 if kinks else 1e-10) * np.abs(phi_ref).max()
