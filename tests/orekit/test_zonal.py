"""Zonal gravity and the compiled propagator against Orekit.

Orekit's Holmes-Featherstone model is given the same EGM2008 zonal coefficients and a
body frame that does not rotate (EME2000; a zonal field is axially symmetric, so
the rotation about the pole does not matter). The accelerations agree to round-off,
and a day's propagation, with the state transition matrix, to integration error.
"""

from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from analytical_astro_prop import EARTH, Gravity, equinoctial_to_cartesian, keplerian_to_equinoctial, numeric, orekit
from analytical_astro_prop.propagation import Propagator

if TYPE_CHECKING:
    from org.orekit.forces import ForceModel
    from org.orekit.frames import Frame
    from org.orekit.time import AbsoluteDate

pytestmark = pytest.mark.orekit

ORBITS = {   # a (km), e, i, raan, argp, nu
    "iss": (EARTH.radius + 420.0, 0.001, np.radians(51.6), 0.3, 0.2, 0.1),
    "sso": (EARTH.radius + 700.0, 0.002, np.radians(98.2), 2.0, 1.0, -0.4),
    "gto": (24400.0, 0.72, np.radians(7.0), -1.2, 3.0, -0.5),
    "molniya": (26560.0, 0.74, np.radians(63.4), 0.7, np.radians(270), 0.2),
    "geo": (42164.0, 2e-4, np.radians(0.05), 2.0, -1.0, 1.0),
}


def _setup(degree: int) -> tuple["Frame", "AbsoluteDate", "ForceModel"]:
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.frames import FramesFactory
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    frame = FramesFactory.getEME2000()
    date = AbsoluteDate(2026, 12, 1, 0, 0, 0.0, TimeScalesFactory.getUTC())
    return frame, date, HolmesFeatherstoneAttractionModel(frame, orekit.zonal_field(EARTH, degree))


def test_zonal_acceleration_matches_holmes_featherstone(jvm: None) -> None:
    """The symbolic zonal acceleration matches Orekit's Holmes-Featherstone model."""
    frame, date, hf = _setup(6)
    xyz = sp.symbols("x y z", real=True)
    ours = numeric(Gravity.of(EARTH, degree=6).perturbation(sp.Matrix(xyz)).flat(), xyz)
    rng = np.random.default_rng(1)
    for _ in range(50):
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(EARTH.radius + 150, 45000)
        a_ref = orekit.acceleration(hf, orekit.state(r, [0, 0, 7.0], date, frame, EARTH.mu))
        assert ours(*r) == pytest.approx(a_ref, rel=1e-12, abs=1e-14 * np.linalg.norm(a_ref))


@pytest.fixture(scope="module")
def propagator() -> Propagator:
    """A propagator under zonal gravity to degree 6."""
    return Propagator([Gravity.of(EARTH, degree=6)], name="zonal6")


@pytest.mark.parametrize("name", ORBITS)
def test_one_day_under_zonal_gravity_with_the_stm(jvm: None, propagator: Propagator, name: str) -> None:
    """Positions agree to a millimetre after a day, and the exact STM with Orekit's
    (integrated from its own Jacobians) to its integration error."""
    frame, date, hf = _setup(6)
    r0, v0 = equinoctial_to_cartesian(keplerian_to_equinoctial(*ORBITS[name]), EARTH.mu)
    duration = 86400.0
    r_ref, v_ref, phi_ref = orekit.Reference(orekit.state(r0, v0, date, frame, EARTH.mu), [hf],
                                             stm=True).propagate_with_stm(date.shiftedBy(duration))
    r, v, phi = propagator.propagate(0.0, r0, v0, duration, stm=True, rtol=1e-13, atol=1e-10)
    assert np.linalg.norm(r - r_ref) < 1e-6        # km
    assert np.linalg.norm(v - v_ref) < 1e-9        # km/s
    assert np.abs(phi - phi_ref).max() < 1e-8 * np.abs(phi_ref).max()
