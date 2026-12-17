"""The compiled Cartesian propagator: the same motion as the SymPy equations under
SciPy, and a state transition matrix that is symplectic, as a Hamiltonian flow's is."""

from collections.abc import Sequence

import numpy as np
import pytest
import sympy as sp

from analytical_astro_prop import EARTH, Gravity, cartesian, equinoctial_to_cartesian, keplerian_to_equinoctial, numeric
from analytical_astro_prop.forces import SympyForce, point_mass
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.types import FloatArray

scipy_integrate = pytest.importorskip("scipy.integrate")

GTO = (24400.0, 0.72, np.radians(7.0), -1.2, 3.0, -0.5)


@pytest.fixture(scope="module")
def zonal4() -> Propagator:
    """A propagator under zonal gravity to degree 4."""
    return Propagator([Gravity.of(EARTH, degree=4)], name="test_zonal4")


def _start(orbit: Sequence[float]) -> tuple[FloatArray, FloatArray]:
    return equinoctial_to_cartesian(keplerian_to_equinoctial(*orbit), EARTH.mu)


def test_matches_the_sympy_equations_under_scipy(zonal4: Propagator) -> None:
    """The compiled propagation ends where SciPy takes the SymPy equations."""
    gravity = Gravity.of(EARTH, degree=4)
    r, v = sp.symbols("x y z", real=True), sp.symbols("vx vy vz", real=True)
    fn = numeric(cartesian(gravity, r, v), [*r, *v])
    r0, v0 = _start(GTO)
    duration = 2 * 2 * np.pi * np.sqrt(GTO[0] ** 3 / EARTH.mu)
    sol = scipy_integrate.solve_ivp(lambda t, s: fn(*s), (0, duration), np.concatenate([r0, v0]),
                                    method="DOP853", rtol=1e-13, atol=1e-10)
    r1, v1 = zonal4.propagate(0.0, r0, v0, duration, rtol=1e-13, atol=1e-10)
    assert np.concatenate([r1, v1]) == pytest.approx(sol.y[:, -1], abs=1e-6)
    a = zonal4.acceleration(0.0, r0)
    assert a == pytest.approx(fn(*r0, *v0)[3:], rel=1e-14)


def test_the_stm_is_symplectic(zonal4: Propagator) -> None:
    """The state transition matrix is symplectic, as a conservative flow's must be."""
    r0, v0 = _start(GTO)
    _, _, phi = zonal4.propagate(0.0, r0, v0, 40000.0, stm=True, rtol=1e-13, atol=1e-10)
    jac = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    assert phi.T @ jac @ phi == pytest.approx(jac, abs=1e-8 * np.abs(phi).max() ** 2)


def test_forces_add_and_a_sympy_force_records() -> None:
    """Two half point masses are one point mass."""
    half = SympyForce(lambda t, r, v: point_mass(r, EARTH.mu / 2))
    two = Propagator([half, half], name="test_halves")
    one = Propagator([Gravity(EARTH.mu)], name="test_point")
    r0, v0 = _start(GTO)
    assert np.concatenate(two.propagate(0, r0, v0, 5000.0)) == pytest.approx(
        np.concatenate(one.propagate(0, r0, v0, 5000.0)), rel=1e-12)
    assert two.jacobian(0.0, r0, v0) == pytest.approx(one.jacobian(0.0, r0, v0), rel=1e-14)
