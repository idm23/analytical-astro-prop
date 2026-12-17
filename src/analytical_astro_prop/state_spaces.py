"""The coordinates an orbit is integrated in, each with its rates and its way to Cartesian.

A :class:`~analytical_astro_prop.propagation.Propagator` holds one :class:`StateSpace` and
asks it for everything that depends on the coordinates: :class:`Cartesian` position and
velocity, osculating :class:`Elements`, or :class:`MeanElements` averaged over a revolution.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, Protocol, TypeAlias, runtime_checkable

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
import sympy as sp

from analytical_astro_prop.element_rates import averaged_rates, gauss_rates, orbit
from analytical_astro_prop.elements import (
    cartesian_to_equinoctial,
    cartesian_to_keplerian,
    equinoctial_to_cartesian,
    keplerian_to_cartesian,
)
from analytical_astro_prop.kepler import Coordinates, mean_from_true, true_from_mean
from analytical_astro_prop.model import STATES, Model
from analytical_astro_prop.types import FloatArray

#: The coordinates a propagator integrates in.
PropagatorCoordinates: TypeAlias = Literal["cartesian", "equinoctial", "keplerian"]

# the state's names in each coordinate system
COORDINATES: dict[PropagatorCoordinates, tuple[str, ...]] = {
    "cartesian": STATES,
    "equinoctial": ("p", "f", "g", "h", "k", "L"),
    "keplerian": ("a", "e", "i", "raan", "argp", "nu"),
}
# the mean elements' names, for averaged propagation
MEAN_COORDINATES: dict[PropagatorCoordinates, tuple[str, ...]] = {
    "equinoctial": ("p", "f", "g", "h", "k", "lam"),
    "keplerian": ("a", "e", "i", "raan", "argp", "M"),
}


class StateSpace(Protocol):
    """Six numbers that say where a spacecraft is and how it moves."""

    @property
    def names(self) -> tuple[str, ...]:
        """The states' names."""
        ...
    def rates(self, model: Model, acceleration: Sequence[int]) -> tuple[list[int], list[hvc.Event]]:
        """The states' rates under an acceleration, and the events that mark their kinks."""
        ...
    def from_cartesian(self, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """The state at a position and velocity."""
        ...
    def to_cartesian(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Position and velocity at a state."""
        ...


@runtime_checkable
class Osculating(StateSpace, Protocol):
    """A state that is the motion itself, not its average: its variations are the motion's too."""

    def carry(self, phi: FloatArray, x0: FloatArray, x1: FloatArray) -> FloatArray:
        """A state transition matrix from ``x0`` to ``x1``, as one of position and velocity."""
        ...


@dataclass(frozen=True)
class Cartesian:
    """Position and velocity."""

    names: tuple[str, ...] = STATES

    def rates(self, model: Model, acceleration: Sequence[int]) -> tuple[list[int], list[hvc.Event]]:
        """``r' = v`` and ``v'`` the acceleration.

        Parameters
        ----------
        model : Model
            The steps of time, position and velocity.
        acceleration : Sequence[int]
            The total acceleration's steps.

        Returns
        -------
        tuple[list[int], list[hvc.Event]]
            The rates' steps, and the model's events.
        """
        return [*model.v, *acceleration], model.events

    def from_cartesian(self, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """The two, one after the other.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km.
        v : npt.ArrayLike
            Velocity, km/s.

        Returns
        -------
        FloatArray
            The state.
        """
        return np.concatenate([r, v]).astype(float)

    def to_cartesian(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The state's two halves.

        Parameters
        ----------
        x : FloatArray
            The state.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Position and velocity.
        """
        return x[:3], x[3:]

    def carry(self, phi: FloatArray, x0: FloatArray, x1: FloatArray) -> FloatArray:
        """The matrix itself.

        Parameters
        ----------
        phi : FloatArray
            The state transition matrix.
        x0 : FloatArray
            The state it starts from.
        x1 : FloatArray
            The state it ends at.

        Returns
        -------
        FloatArray
            ``phi``.
        """
        return phi


@dataclass(frozen=True)
class Elements:
    """Osculating orbital elements about a point mass ``mu``, by Gauss's variational equations."""

    kind: Coordinates
    mu: float

    @property
    def names(self) -> tuple[str, ...]:
        """The elements' names."""
        return COORDINATES[self.kind]

    def rates(self, model: Model, acceleration: Sequence[int]) -> tuple[list[int], list[hvc.Event]]:
        """Gauss's equations under the perturbing acceleration.

        Parameters
        ----------
        model : Model
            The steps of time, position and velocity.
        acceleration : Sequence[int]
            The perturbing acceleration's steps (all but the point mass).

        Returns
        -------
        tuple[list[int], list[hvc.Event]]
            The rates' steps, and the model's events.
        """
        return gauss_rates(model, self.kind, self.names, list(acceleration), self.mu)

    def from_cartesian(self, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """The elements of the orbit through a position and velocity.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km.
        v : npt.ArrayLike
            Velocity, km/s.

        Returns
        -------
        FloatArray
            The elements.
        """
        convert = cartesian_to_equinoctial if self.kind == "equinoctial" else cartesian_to_keplerian
        return convert(r, v, self.mu)

    def to_cartesian(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Position and velocity on the orbit with these elements.

        Parameters
        ----------
        x : FloatArray
            The elements.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Position and velocity.
        """
        convert = equinoctial_to_cartesian if self.kind == "equinoctial" else keplerian_to_cartesian
        return convert(x, self.mu)

    @cached_property
    def jacobian(self) -> Callable[[FloatArray], FloatArray]:
        """``d(r, v)/d(elements)`` as a NumPy function of the elements."""
        el = sp.symbols(self.names, real=True)
        pos, vel, _ = orbit(self.kind, el, self.mu)
        jac = sp.Matrix([*pos.flat(), *vel.flat()]).jacobian(sp.Matrix(el))
        fn = sp.lambdify(el, jac, modules="numpy", cse=True)
        return lambda x: np.asarray(fn(*x), dtype=float)

    def carry(self, phi: FloatArray, x0: FloatArray, x1: FloatArray) -> FloatArray:
        """The elements' matrix as ``d(r, v)(x1) / d(r, v)(x0)``, by the chain rule at both ends.

        Parameters
        ----------
        phi : FloatArray
            The elements' state transition matrix.
        x0 : FloatArray
            The elements it starts from.
        x1 : FloatArray
            The elements it ends at.

        Returns
        -------
        FloatArray
            The matrix in position and velocity.
        """
        return self.jacobian(x1) @ phi @ np.linalg.inv(self.jacobian(x0))


@dataclass(frozen=True)
class MeanElements:
    """Mean elements, their rates averaged over a revolution on ``nodes`` Gauss-Legendre points.

    They are read as the osculating elements of the same orbit, with the mean angle for the
    true one: the short-periodic terms are neither removed nor added.
    """

    osculating: Elements
    nodes: int

    @property
    def names(self) -> tuple[str, ...]:
        """The mean elements' names."""
        return MEAN_COORDINATES[self.osculating.kind]

    def rates(self, model: Model, acceleration: Sequence[int]) -> tuple[list[int], list[hvc.Event]]:
        """The mean of Gauss's equations over the revolution centred on now.

        Parameters
        ----------
        model : Model
            The steps of time, position and velocity.
        acceleration : Sequence[int]
            The perturbing acceleration's steps (all but the point mass).

        Returns
        -------
        tuple[list[int], list[hvc.Event]]
            The rates' steps, and no events: kinks are averaged over.
        """
        el = self.osculating
        return averaged_rates(model.graph, el.kind, self.names, list(acceleration), el.mu, self.nodes), []

    def from_cartesian(self, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """The osculating elements, with the mean angle.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km.
        v : npt.ArrayLike
            Velocity, km/s.

        Returns
        -------
        FloatArray
            The state.
        """
        return mean_from_true(self.osculating.kind, self.osculating.from_cartesian(r, v))

    def to_cartesian(self, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Position and velocity on the mean orbit.

        Parameters
        ----------
        x : FloatArray
            The mean elements.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Position and velocity.
        """
        return self.osculating.to_cartesian(true_from_mean(self.osculating.kind, x))


def state_space(
    coordinates: PropagatorCoordinates, mu: float | None, central_mu: float | None, averaged: bool, nodes: int,
) -> StateSpace:
    """The state space a propagator's options name.

    Parameters
    ----------
    coordinates : PropagatorCoordinates
        The coordinates.
    mu : float | None
        The central body's gravitational parameter as given, km^3/s^2.
    central_mu : float | None
        The same, as the force that holds the point mass has it.
    averaged : bool
        Whether the elements are mean elements.
    nodes : int
        Points per revolution, when averaged.

    Returns
    -------
    StateSpace
        The state space.

    Raises
    ------
    ValueError
        If orbital elements have no ``mu``, or two that differ.
    """
    if coordinates == "cartesian":
        return Cartesian()
    if mu is None:
        if central_mu is None:
            raise ValueError("orbital elements need the central body's mu: a force with "
                             "its point mass, or mu=")
        mu = central_mu
    elif central_mu is not None and central_mu != float(mu):
        raise ValueError(f"mu={mu}, but a force's point mass has {central_mu}")
    elements = Elements(coordinates, float(mu))
    return MeanElements(elements, nodes) if averaged else elements
