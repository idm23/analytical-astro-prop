"""Averaged propagation against Orekit's DSST (Danielson et al. 1995) in mean elements.

From the same mean equinoctial state, a day of LEO under the zonal field, the Sun and
Moon, and drag. DSST averages each force analytically (zonal and third-body series) or
by Gauss quadrature over the true longitude (drag); ours by Gauss-Legendre quadrature
over the mean longitude with every force at the time the orbit passes. The mean
elements agree to a micrometre under the zonal field and to millimetres with the Sun,
Moon and drag, where the drift itself is up to 250 m.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from analytical_astro_prop import EARTH, Gravity, atmosphere, ephemerides, orekit
from analytical_astro_prop.propagation import Force, Propagator
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray

if TYPE_CHECKING:
    from org.orekit.frames import Frame
    from org.orekit.propagation.semianalytical.dsst.forces import DSSTForceModel

pytestmark = pytest.mark.orekit

EPOCH = Epoch.from_utc(2026, 6, 1)
A0, EX, EY, HX, HY, LM = 6778.0, 0.001, -0.002, 0.45, 0.12, 0.3      # mean equinoctial, km and rad
MASS, AREA, CD = 150.0, 1.5, 2.2
T = 86400.0
CASES = ("zonal", "sun_and_moon", "drag")


@dataclass(frozen=True)
class _Orekit:
    gcrf: "Frame"
    cases: dict[str, tuple[list["DSSTForceModel"], list[Force]]]


@pytest.fixture(scope="module")
def ok(jvm: None) -> _Orekit:
    """Orekit's semianalytic force models paired with ours, case by case."""
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.models.earth.atmosphere import SimpleExponentialAtmosphere
    from org.orekit.propagation.semianalytical.dsst.forces import DSSTAtmosphericDrag, DSSTThirdBody, DSSTZonal
    from org.orekit.utils import Constants, IERSConventions
    gcrf = FramesFactory.getGCRF()
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf)
    mu = EARTH.mu * 1e9

    def zonal(degree: int) -> "DSSTZonal":
        return DSSTZonal(gcrf, GravityFieldFactory.getUnnormalizedProvider(orekit.zonal_field(EARTH, degree)))
    return _Orekit(gcrf=gcrf, cases={
        "zonal": ([zonal(6)], [Gravity.of(EARTH, degree=6)]),
        "sun_and_moon": ([zonal(2), DSSTThirdBody(CelestialBodyFactory.getSun(), mu),
                          DSSTThirdBody(CelestialBodyFactory.getMoon(), mu)],
                         [Gravity.of(EARTH, degree=2), ephemerides.ThirdBody("sun"), ephemerides.ThirdBody("moon")]),
        "drag": ([zonal(2), DSSTAtmosphericDrag(SimpleExponentialAtmosphere(earth, 3.0e-12, 400e3, 60e3), CD, AREA,
                                                mu)],
                 [Gravity.of(EARTH, degree=2),
                  atmosphere.Drag(atmosphere.SimpleExponential(3.0e-12, 400.0, 60.0),
                                  atmosphere.IsotropicDrag(AREA, CD, MASS))]),
    })


def _dsst(ok: _Orekit, forces: Sequence["DSSTForceModel"]) -> FloatArray:
    from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
    from org.orekit.orbits import EquinoctialOrbit, OrbitType, PositionAngleType
    from org.orekit.propagation import PropagationType, SpacecraftState
    from org.orekit.propagation.semianalytical.dsst import DSSTPropagator
    date = orekit.date(EPOCH)
    orbit = EquinoctialOrbit(A0 * 1e3, EX, EY, HX, HY, LM, PositionAngleType.MEAN, ok.gcrf, date, EARTH.mu * 1e9)
    tol = DSSTPropagator.tolerances(1e-3, orbit)
    prop = DSSTPropagator(DormandPrince853Integrator(1.0, T, tol[0], tol[1]), PropagationType.MEAN)
    prop.setInitialState(SpacecraftState(orbit, MASS), PropagationType.MEAN)
    for f in forces:
        prop.addForceModel(f)
    o = OrbitType.EQUINOCTIAL.convertType(prop.propagate(date.shiftedBy(T)).getOrbit())
    ex, ey = o.getEquinoctialEx(), o.getEquinoctialEy()
    return np.array([o.getA() * 1e-3 * (1 - ex * ex - ey * ey), ex, ey, o.getHx(), o.getHy(), o.getLM()])


@pytest.mark.parametrize("case", CASES)
def test_a_day_of_mean_elements_against_dsst(ok: _Orekit, case: str) -> None:
    """A day of mean elements matches Orekit's semianalytic propagator."""
    ref_forces, forces = ok.cases[case]
    x0 = np.array([A0 * (1 - EX * EX - EY * EY), EX, EY, HX, HY, LM])
    prop = Propagator(forces, epoch=EPOCH, name=f"test_dsst_{case}", coordinates="equinoctial", averaged=True,
                      mu=EARTH.mu)
    ours = prop.integrate(0.0, x0, T, rtol=1e-13, atol=1e-13)
    ref = _dsst(ok, ref_forces)
    assert ours[0] == pytest.approx(ref[0], abs=1e-5)                 # p to a centimetre
    assert ours[1:3] == pytest.approx(ref[1:3], abs=1e-8)
    assert ours[3:5] == pytest.approx(ref[3:5], abs=1e-9)
    assert ours[5] == pytest.approx(ref[5], abs=1e-7)                 # lam to a metre along track
