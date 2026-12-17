"""Each state space on its own: there and back, and its Jacobian, without compiling anything."""

import numpy as np
import pytest

from analytical_astro_prop import EARTH
from analytical_astro_prop.elements import keplerian_to_cartesian
from analytical_astro_prop.state_spaces import Cartesian, Elements, MeanElements, Osculating, StateSpace, state_space

MU = EARTH.mu
EQUINOCTIAL, KEPLERIAN = Elements("equinoctial", MU), Elements("keplerian", MU)
SPACES: list[StateSpace] = [Cartesian(), EQUINOCTIAL, KEPLERIAN, MeanElements(EQUINOCTIAL, 32),
                            MeanElements(KEPLERIAN, 32)]
R, V = keplerian_to_cartesian((7200.0, 0.06, 0.9, 0.7, 2.1, 0.4), MU)


@pytest.mark.parametrize("space", SPACES, ids=lambda s: f"{type(s).__name__}-{s.names[0]}")
def test_there_and_back(space: StateSpace) -> None:
    """A position and velocity survive the trip through the coordinates."""
    r, v = space.to_cartesian(space.from_cartesian(R, V))
    assert r == pytest.approx(R, rel=1e-12)
    assert v == pytest.approx(V, rel=1e-12)


@pytest.mark.parametrize("space", [EQUINOCTIAL, KEPLERIAN], ids=lambda s: s.kind)
def test_the_jacobian_is_the_derivative(space: Elements) -> None:
    """It matches central differences of the conversion."""
    x = space.from_cartesian(R, V)
    jac = space.jacobian(x)
    for k in range(6):
        h = np.zeros(6)
        h[k] = 1e-6 * max(1.0, abs(x[k]))
        ahead, behind = (np.concatenate(space.to_cartesian(x + d)) for d in (h, -h))
        assert jac[:, k] == pytest.approx((ahead - behind) / (2 * h[k]), rel=1e-6, abs=1e-6)


def test_only_a_motion_itself_carries_its_variations() -> None:
    """Mean elements have no Cartesian state transition matrix, which is why they are not `Osculating`."""
    assert [isinstance(s, Osculating) for s in SPACES] == [True, True, True, False, False]


def test_mu_comes_from_the_forces_or_the_caller() -> None:
    """Elements need one value of it, and two that differ are an error."""
    assert state_space("keplerian", None, MU, averaged=False, nodes=32) == KEPLERIAN
    assert state_space("keplerian", MU, None, averaged=False, nodes=32) == KEPLERIAN
    with pytest.raises(ValueError, match="need the central body's mu"):
        state_space("keplerian", None, None, averaged=False, nodes=32)
    with pytest.raises(ValueError, match="point mass has"):
        state_space("keplerian", MU, 2.0 * MU, averaged=False, nodes=32)
