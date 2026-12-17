"""Propagation in orbital elements: the same forces give the same motion, and the same
state transition matrix, in Cartesian, modified equinoctial and Keplerian coordinates;
Gauss's equations are the chain rule through the elements."""

from collections.abc import Mapping
from typing import cast

import numpy as np
import pytest
import sympy as sp

from analytical_astro_prop import EARTH, Gravity, keplerian_to_equinoctial
from analytical_astro_prop.elements import cartesian_to_keplerian, equinoctial_to_cartesian, keplerian_to_cartesian
from analytical_astro_prop.forces import SympyForce
from analytical_astro_prop.gravity import Field, GravityField
from analytical_astro_prop.propagation import COORDINATES, Force, Propagator, PropagatorCoordinates
from analytical_astro_prop.state_spaces import Elements
from tests.gravity_files import AE, MU, random_field

# an inclined, eccentric low orbit (nothing singular for the Keplerian elements)
ORBIT = (7200.0, 0.06, np.radians(51.0), 0.7, 2.1, 0.4)
PERIOD = 2 * np.pi * np.sqrt(ORBIT[0] ** 3 / EARTH.mu)


def _forces() -> list[Force]:
    """J2 to J4 with the point mass, a drag-like force on the velocity and a small
    force turning with time."""
    def drag(t: sp.Symbol, r: sp.Matrix, v: sp.Matrix) -> sp.Matrix:
        speed = sp.sqrt(sp.Add(*(c ** 2 for c in v.flat())))
        return sp.Matrix(-2e-8 * speed * sp.Matrix(v))

    def turning(t: sp.Symbol, r: sp.Matrix, v: sp.Matrix) -> sp.Matrix:
        return 3e-9 * sp.Matrix([sp.cos(1e-3 * t), sp.sin(1e-3 * t), 0.3])
    return [Gravity.of(EARTH, degree=4), SympyForce(drag), SympyForce(turning)]


@pytest.fixture(scope="module")
def propagators() -> dict[str, Propagator]:
    """The same forces, propagated in every coordinate system."""
    return {c: Propagator(_forces(), name=f"test_coords_{c}", coordinates=c) for c in COORDINATES}


def test_every_coordinate_system_flies_the_same_orbit(propagators: Mapping[str, Propagator]) -> None:
    """Every coordinate system ends at the same position and velocity."""
    r0, v0 = keplerian_to_cartesian(ORBIT, EARTH.mu)
    duration = 3 * PERIOD
    ends = {c: np.concatenate(p.propagate(0.0, r0, v0, duration, rtol=1e-13, atol=1e-13))
            for c, p in propagators.items()}
    for c in ("equinoctial", "keplerian"):
        assert ends[c] == pytest.approx(ends["cartesian"], abs=2e-7), c
    # the elements' own state, and the central mu taken from the gravity's point mass
    p = propagators["keplerian"]
    assert p.mu == EARTH.mu
    x = p.integrate(0.0, cartesian_to_keplerian(r0, v0, EARTH.mu), duration, rtol=1e-13, atol=1e-13)
    assert np.concatenate(keplerian_to_cartesian(x, EARTH.mu)) == pytest.approx(ends["cartesian"], abs=2e-7)


def test_gauss_equations_are_the_chain_rule(propagators: Mapping[str, Propagator]) -> None:
    """At any state the elements' rates are d(elements)/d(r, v) times (v, a): the
    perturbing acceleration through Gauss's equations, and the point mass in closed form."""
    cart = propagators["cartesian"]
    rng = np.random.default_rng(3)
    for c in ("equinoctial", "keplerian"):
        p = propagators[c]
        assert isinstance(p.space, Elements)
        for _ in range(5):
            orbit = (rng.uniform(6800, 9000), rng.uniform(0.01, 0.2), rng.uniform(0.3, 1.4),
                     *rng.uniform(0, 2 * np.pi, 3))
            r, v = keplerian_to_cartesian(orbit, EARTH.mu)
            t = rng.uniform(0, 5000)
            x = p.from_cartesian(r, v)
            expected = np.linalg.solve(p.space.jacobian(x), cart.rates(t, np.concatenate([r, v])))
            assert p.rates(t, x) == pytest.approx(expected, rel=1e-10, abs=1e-14), c


def test_the_state_transition_matrix_is_the_same(propagators: Mapping[str, Propagator]) -> None:
    """Every coordinate system gives the same Cartesian state transition matrix."""
    r0, v0 = keplerian_to_cartesian(ORBIT, EARTH.mu)
    duration = 1.5 * PERIOD
    _, _, ref = propagators["cartesian"].propagate(0.0, r0, v0, duration, stm=True, rtol=1e-13, atol=1e-13)
    for c in ("equinoctial", "keplerian"):
        _, _, phi = propagators[c].propagate(0.0, r0, v0, duration, stm=True, rtol=1e-13, atol=1e-13)
        assert phi == pytest.approx(ref, rel=1e-6, abs=1e-8 * np.abs(ref).max()), c


def test_a_central_gravity_field_leaves_its_point_mass_to_the_elements() -> None:
    """In orbital elements a central field records only its harmonics."""
    c_nm, s_nm = random_field(5)
    field = Field(MU * 1e-9, AE * 1e-3, c_nm, s_nm)
    central = GravityField(field, orientation=None)
    p = Propagator([central], name="test_coords_field", coordinates="equinoctial")
    assert p.mu == field.mu
    q = Propagator([GravityField(field, central=False, orientation=None)], name="test_coords_field_nc",
                   coordinates="equinoctial", mu=field.mu)
    x = keplerian_to_equinoctial(*ORBIT)
    assert p.rates(0.0, x) == pytest.approx(q.rates(0.0, x), rel=1e-14)
    cart = Propagator([central], name="test_coords_field_cart")
    r0, v0 = equinoctial_to_cartesian(x, field.mu)
    duration = 2 * PERIOD
    ref = np.concatenate(cart.propagate(0.0, r0, v0, duration, rtol=1e-13, atol=1e-13))
    assert np.concatenate(p.propagate(0.0, r0, v0, duration, rtol=1e-13, atol=1e-13)) == pytest.approx(ref, abs=2e-7)


def test_elements_need_one_central_mu() -> None:
    """Orbital elements without a central point mass, or with two, raise."""
    with pytest.raises(ValueError, match="central body's mu"):
        Propagator([SympyForce(lambda t, r, v: sp.Matrix([0, 0, 1e-9]))], coordinates="keplerian")
    with pytest.raises(ValueError, match="point mass has"):
        Propagator([Gravity(EARTH.mu)], coordinates="equinoctial", mu=1.0)
    with pytest.raises(ValueError, match="coordinates are one of"):
        Propagator([Gravity(EARTH.mu)], coordinates=cast("PropagatorCoordinates", "polar"))
    p = Propagator([Gravity(EARTH.mu)], coordinates="equinoctial", name="test_coords_kepler")
    with pytest.raises(ValueError, match="orbital elements"):
        p.acceleration(0.0, [7000.0, 0, 0])
    # two-body: only L moves, at the closed-form rate
    x = keplerian_to_equinoctial(*ORBIT)
    rates = p.rates(0.0, x)
    q = 1 + x[1] * np.cos(x[5]) + x[2] * np.sin(x[5])
    assert rates[:5] == pytest.approx(np.zeros(5), abs=1e-20)
    assert rates[5] == pytest.approx(np.sqrt(EARTH.mu * x[0]) * (q / x[0]) ** 2, rel=1e-15)


@pytest.mark.data
def test_the_full_forces_in_equinoctial_elements() -> None:
    """A field turning with the Earth (with its point mass), the Sun and Moon, NRLMSISE-00
    drag and radiation pressure with shadows (whose kinks are events, carried into the
    elements): the same orbit in elements as in Cartesian coordinates."""
    from analytical_astro_prop import gravity
    from analytical_astro_prop.atmosphere import Drag, IsotropicDrag
    from analytical_astro_prop.ephemerides import ThirdBody
    from analytical_astro_prop.nrlmsise00 import NRLMSISE00
    from analytical_astro_prop.radiation import IsotropicRadiation, SolarRadiationPressure
    from analytical_astro_prop.timescales import Epoch

    def forces() -> list[Force]:
        return [gravity.GravityField(gravity.eigen6s(8)), ThirdBody("sun"), ThirdBody("moon"),
                Drag(NRLMSISE00(), IsotropicDrag(area=1.5, cd=2.2, mass=150.0)),
                SolarRadiationPressure(IsotropicRadiation(area=1.5, cr=1.5, mass=150.0), occulting=("moon",))]
    epoch = Epoch.from_utc(2026, 6, 1)
    cart = Propagator(forces(), epoch=epoch, name="test_coords_full_cart")
    mee = Propagator(forces(), epoch=epoch, name="test_coords_full_mee", coordinates="equinoctial")
    assert mee.model.events and len(mee.system.events) == len(cart.system.events)
    orbit = (6778.0, 0.002, np.radians(53.0), 0.3, 1.0, 0.0)
    mu = mee.mu
    assert mu is not None
    r0, v0 = keplerian_to_cartesian(orbit, mu)
    duration = 2 * 2 * np.pi * np.sqrt(orbit[0] ** 3 / mu)
    ref = np.concatenate(cart.propagate(0.0, r0, v0, duration, rtol=1e-13, atol=1e-13))
    assert np.concatenate(mee.propagate(0.0, r0, v0, duration, rtol=1e-13, atol=1e-13)) == pytest.approx(ref, abs=1e-6)
