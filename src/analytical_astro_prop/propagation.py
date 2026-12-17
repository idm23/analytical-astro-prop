"""Numerical propagation: the equations of motion compiled with their variational equations.

A :class:`Propagator` sums force models on one
:class:`~hybrid_variational_compiler.Graph`, as Cartesian equations of motion in the
GCRF

    r' = v,    v' = sum of the forces' accelerations (t, r, v)

in km and s (``t`` in seconds since the propagator's ``epoch``), and compiles them with
``hybrid_variational_compiler``: the rates, their exact Jacobian, and the state
transition matrix's equations, integrated in C by ``fast_numerical_integration``.

The same forces propagate in orbital elements too (``coordinates``): modified
equinoctial ``(p, f, g, h, k, L)`` or Keplerian ``(a, e, i, raan, argp, nu)``, by Gauss's
variational equations (:mod:`analytical_astro_prop.dynamics`). The central body's point
mass is then integrated in closed form (only ``L`` or ``nu`` moves under it), and the
forces give the rest, the perturbing acceleration, evaluated at the position and
velocity of the elements: a force whose acceleration includes the point mass (a
:class:`~analytical_astro_prop.forces.Gravity`, a central
:class:`~analytical_astro_prop.gravity.GravityField`) records only the rest, through
:meth:`Model.central`, so the same forces serve in every coordinate system.

With ``averaged`` the elements are mean elements and their rates are averaged over one
revolution: the state's angle is the mean longitude ``lam`` (or the mean anomaly ``M``),
which turns uniformly in time, and each rate is the mean of Gauss's equations over the
revolution centred on now, ``lam + s`` for ``s`` in ``[-pi, pi]``, along the Keplerian
orbit of the mean elements, each force taken at the time the orbit passes,
``t + s / n``: a first-order average (Danielson et al. 1995, the semianalytic satellite
theory), evaluated by Gauss-Legendre quadrature in C
(:meth:`hybrid_variational_compiler.Graph.quadrature`). The mean angle advances at
``n`` plus the mean of its perturbation. A force's kinks are averaged over, not events;
the quadrature converges more slowly across them. The resonances of the Earth's rotation
with the orbit are not singled out: the forces turn with the Earth as the orbit is flown
over the window.

A force model is any object with ``on_graph(model)``, which records its acceleration on
``model.graph`` and returns it as three step ids. A :class:`Model` gives it the steps
of time, position and velocity, the epoch, and *segment data*: quantities that a
force needs as functions of time (Earth orientation, ephemerides) enter the
equations as parameters that hold polynomial coefficients over one segment of the
propagation. The propagation is split into segments at 0h UTC, and each segment
gets its own coefficients. Inside a segment the quantities are polynomials in
``t``, so their time derivatives are exact too.
"""

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Literal, TypeAlias, overload

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
import sympy as sp
from hybrid_variational_compiler.build import Kernels
from hybrid_variational_compiler.results import PropagationFailure

from analytical_astro_prop.element_rates import averaged_rates, gauss_rates, orbit
from analytical_astro_prop.elements import (
    cartesian_to_equinoctial,
    cartesian_to_keplerian,
    equinoctial_to_cartesian,
    keplerian_to_cartesian,
)
from analytical_astro_prop.kepler import Coordinates, mean_from_true, true_from_mean
from analytical_astro_prop.model import STATES, Force, Model, NodeMatrices, chebyshev
from analytical_astro_prop.timescales import Epoch, _civil_from_days
from analytical_astro_prop.types import FloatArray

#: What a force model needs is part of this module's interface too.
__all__ = ["COORDINATES", "MEAN_COORDINATES", "STATES", "Force", "IntegrateResult", "Model", "NodeMatrices",
           "PropagateResult", "Propagator", "PropagatorCoordinates", "StepOptions", "chebyshev"]

#: The coordinates a propagator integrates in.
PropagatorCoordinates: TypeAlias = Literal["cartesian", "equinoctial", "keplerian"]
#: What :meth:`Propagator.propagate` returns: ``(r, v)``, with ``Phi`` and the event times as asked.
PropagateResult: TypeAlias = (tuple[FloatArray, FloatArray] | tuple[FloatArray, FloatArray, FloatArray]
                              | tuple[FloatArray, FloatArray, list[float]]
                              | tuple[FloatArray, FloatArray, FloatArray, list[float]])
#: What :meth:`Propagator.integrate` returns: ``x``, with ``Phi`` and the event times as asked.
IntegrateResult: TypeAlias = (FloatArray | tuple[FloatArray, FloatArray] | tuple[FloatArray, list[float]]
                              | tuple[FloatArray, FloatArray, list[float]])


@dataclass(frozen=True)
class StepOptions:
    """How the kernels' ``propagate`` steps (see it for each option). Leave a
    propagator's ``options`` out for :meth:`for_model`'s."""

    method: str = "DOP853"
    stm_rtol: float | None = None
    stm_atol: float | None = None
    max_events: int = 10000
    first_step: float | None = None
    max_step: float | None = None
    event_detection: str = "endpoints"
    n_interior: int = 4
    step_to_event: bool = False

    @classmethod
    def for_model(cls, model: "Model") -> "StepOptions":
        """The default options for a model.

        Where the model has events, which mark kinks of the rates, each is reached by stepping to
        it (on a step's interpolant the state would carry the error from past it), and steps are
        searched inside for a pair of crossings (an apse near a node).

        Parameters
        ----------
        model : Model
            The propagator's model.

        Returns
        -------
        StepOptions
            The options.
        """
        if model.events:
            return cls(step_to_event=True, event_detection="interior", n_interior=4)
        return cls()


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


class Propagator:
    """Equations of motion under ``forces``, compiled once (and cached). ``epoch`` is the
    instant ``t = 0``; forces that depend on the date need it.

    ``coordinates`` is ``"cartesian"`` (the default), ``"equinoctial"`` or
    ``"keplerian"`` (:data:`COORDINATES` names the states). In orbital elements the
    central body's ``mu`` comes from the force that holds its point mass, or is given.
    ``averaged`` (in orbital elements) propagates mean elements
    (:data:`MEAN_COORDINATES`), averaging over ``nodes`` Gauss-Legendre points per
    revolution.
    """

    def __init__(self, forces: Iterable[Force], epoch: Epoch | None = None, name: str = "orbit",
                 coordinates: PropagatorCoordinates = "cartesian", mu: float | None = None,
                 averaged: bool = False, nodes: int = 32) -> None:
        if coordinates not in COORDINATES:
            raise ValueError(f"coordinates are one of {sorted(COORDINATES)}, not {coordinates!r}")
        if averaged and coordinates == "cartesian":
            raise ValueError("averaging is over orbital elements: coordinates 'equinoctial' or 'keplerian'")
        self.forces = list(forces)
        self.coordinates: PropagatorCoordinates = coordinates
        self.averaged = bool(averaged)
        self.states = MEAN_COORDINATES[coordinates] if averaged else COORDINATES[coordinates]
        m = self.model = Model(epoch, split_central=coordinates != "cartesian")
        g = m.graph
        a = [g.zero] * 3
        for force in self.forces:
            fa = force.on_graph(m)
            a = [g.add(ai, fi) for ai, fi in zip(a, fa, strict=True)]
        self.graph = g
        self.mu = mu
        rates: list[int]
        events: list[hvc.Event]
        if coordinates == "cartesian":
            rates, events = [*m.v, *a], m.events
        else:
            if mu is None:
                if m.central_mu is None:
                    raise ValueError("orbital elements need the central body's mu: a force with "
                                     "its point mass, or mu=")
                mu = self.mu = float(m.central_mu)
            elif m.central_mu is not None and float(m.central_mu) != float(mu):
                raise ValueError(f"mu={mu}, but a force's point mass has {m.central_mu}")
            if averaged:
                rates, events = averaged_rates(g, coordinates, self.states, a, float(mu), int(nodes)), []
            else:
                rates, events = gauss_rates(m, coordinates, self.states, a, float(mu))
        self.system = hvc.System(g, list(self.states), rates, params=m.params, events=events,
                                 name=name)
        self._kernels: Kernels | None = None

    @property
    def _elements(self) -> Coordinates:
        """The orbital elements this propagator is in (not Cartesian)."""
        if self.coordinates == "cartesian":
            raise ValueError("this propagator is in Cartesian coordinates")
        return self.coordinates

    @property
    def _mu(self) -> float:
        if self.mu is None:
            raise ValueError("this propagator has no central mu")
        return self.mu
    def from_cartesian(self, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """The state in the propagator's coordinates, from position and velocity.

        For averaged propagation these are the osculating elements in the mean elements' set (the
        mean angle for the true one): the short-periodic terms are not removed.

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
        if self.coordinates == "cartesian":
            return np.concatenate([r, v]).astype(float)
        convert = cartesian_to_equinoctial if self.coordinates == "equinoctial" else cartesian_to_keplerian
        x = convert(r, v, self._mu)
        return mean_from_true(self.coordinates, x) if self.averaged else x

    def to_cartesian(self, x: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Position and velocity, from the state in the propagator's coordinates.

        Averaged elements are read as osculating ones: the short-periodic terms are not added.

        Parameters
        ----------
        x : npt.ArrayLike
            The state, in the propagator's coordinates.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Position and velocity.
        """
        x = np.asarray(x, dtype=float)
        if self.coordinates == "cartesian":
            return x[:3], x[3:]
        if self.averaged:
            x = true_from_mean(self.coordinates, x)
        convert = equinoctial_to_cartesian if self.coordinates == "equinoctial" else keplerian_to_cartesian
        return convert(x, self._mu)

    @cached_property
    def _cartesian_jacobian(self) -> Callable[[FloatArray], FloatArray]:
        """``d(r, v)/d(state)`` as a NumPy function of the state."""
        el = sp.symbols(self.states, real=True)
        pos, vel, _ = orbit(self._elements, el, self._mu)
        jac = sp.Matrix([*pos.flat(), *vel.flat()]).jacobian(sp.Matrix(el))
        fn = sp.lambdify(el, jac, modules="numpy", cse=True)
        return lambda x: np.asarray(fn(*x), dtype=float)

    @property
    def epoch(self) -> Epoch | None:
        """The instant ``t = 0``, or None if no force needs the date."""
        return self.model.epoch

    @property
    def kernels(self) -> Kernels:
        """The compiled kernels (compiled on first use)."""
        if self._kernels is None:
            self._kernels = self.system.compile()
        return self._kernels

    def segment(self, t: float) -> tuple[float, float]:
        """The segment of the propagation holding a time.

        It is the UTC day, cut at the model's breakpoints and partitions, or everything when no
        force uses segment data.

        Parameters
        ----------
        t : float
            Time, s from the epoch.

        Returns
        -------
        tuple[float, float]
            The segment's ends, s from the epoch.

        Raises
        ------
        ValueError
            If a force depends on the date and the propagator has no epoch.
        """
        if not self.model.params:
            return -math.inf, math.inf
        if self.epoch is None:
            raise ValueError("a force that depends on the date needs the propagator's epoch")
        e = self.epoch + t
        day = math.floor(e.mjd_utc())
        a = Epoch.from_utc(*_civil_from_days(day)) - self.epoch
        b = Epoch.from_utc(*_civil_from_days(day + 1)) - self.epoch
        for bp in self.model.breakpoints:
            if a < bp <= t:
                a = bp
            elif t < bp < b:
                b = bp
        for cell in self.model.partitions:
            ca, cb = cell(t)
            if cb <= t:                       # t rounded onto the cell's end
                ca, cb = cell(t + 1e-6)
            a, b = max(a, ca), min(b, cb)
        return a, b

    def _params(self, t: float) -> FloatArray | None:
        if not self.model.params:
            return None
        return self.model.values(*self.segment(t))

    def rates(self, t: float, x: npt.ArrayLike) -> FloatArray:
        """The state's rates, in the propagator's coordinates.

        Parameters
        ----------
        t : float
            Time, s from the epoch.
        x : npt.ArrayLike
            The state, in the propagator's coordinates.

        Returns
        -------
        FloatArray
            One rate per state.
        """
        return self.kernels.rhs(float(t), np.asarray(x, dtype=float), self._params(t))

    def rates_jacobian(self, t: float, x: npt.ArrayLike) -> FloatArray:
        """The exact derivative of the rates with respect to the state, in the propagator's coordinates.

        Parameters
        ----------
        t : float
            Time, s from the epoch.
        x : npt.ArrayLike
            The state, in the propagator's coordinates.

        Returns
        -------
        FloatArray
            The 6 x 6 matrix.
        """
        return self.kernels.jacobian(float(t), np.asarray(x, dtype=float), self._params(t))

    def _cartesian(self) -> None:
        if self.coordinates != "cartesian":
            raise ValueError("this propagator is in orbital elements: use rates()")

    def acceleration(self, t: float, r: npt.ArrayLike, v: npt.ArrayLike = (0.0, 0.0, 0.0)) -> FloatArray:
        """The total acceleration, in Cartesian coordinates.

        Parameters
        ----------
        t : float
            Time, s from the epoch.
        r : npt.ArrayLike
            Position, km.
        v : npt.ArrayLike, default (0.0, 0.0, 0.0)
            Velocity, km/s.

        Returns
        -------
        FloatArray
            Acceleration, km/s^2.

        Raises
        ------
        ValueError
            If the propagator is in orbital elements.
        """
        self._cartesian()
        return self.rates(t, np.concatenate([r, v]))[3:]

    def jacobian(self, t: float, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """The exact ``d(v, a)/d(r, v)``, in Cartesian coordinates.

        Parameters
        ----------
        t : float
            Time, s from the epoch.
        r : npt.ArrayLike
            Position, km.
        v : npt.ArrayLike
            Velocity, km/s.

        Returns
        -------
        FloatArray
            The 6 x 6 matrix.

        Raises
        ------
        ValueError
            If the propagator is in orbital elements.
        """
        self._cartesian()
        return self.rates_jacobian(t, np.concatenate([r, v]))

    @overload
    def propagate(self, t0: float, r0: npt.ArrayLike, v0: npt.ArrayLike, t1: float, *, stm: Literal[False] = False,
                  events: Literal[False] = False, rtol: float = 1e-12, atol: float = 1e-12,
                  options: StepOptions | None = None) -> tuple[FloatArray, FloatArray]: ...
    @overload
    def propagate(self, t0: float, r0: npt.ArrayLike, v0: npt.ArrayLike, t1: float, *, stm: Literal[True],
                  events: Literal[False] = False, rtol: float = 1e-12, atol: float = 1e-12,
                  options: StepOptions | None = None) -> tuple[FloatArray, FloatArray, FloatArray]: ...
    @overload
    def propagate(self, t0: float, r0: npt.ArrayLike, v0: npt.ArrayLike, t1: float, *, stm: Literal[False] = False,
                  events: Literal[True], rtol: float = 1e-12, atol: float = 1e-12,
                  options: StepOptions | None = None) -> tuple[FloatArray, FloatArray, list[float]]: ...
    @overload
    def propagate(self, t0: float, r0: npt.ArrayLike, v0: npt.ArrayLike, t1: float, *, stm: Literal[True],
                  events: Literal[True], rtol: float = 1e-12, atol: float = 1e-12,
                  options: StepOptions | None = None) -> tuple[FloatArray, FloatArray, FloatArray, list[float]]: ...
    @overload
    def propagate(self, t0: float, r0: npt.ArrayLike, v0: npt.ArrayLike, t1: float, *, stm: bool = False,
                  events: bool = False,
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> PropagateResult: ...
    def propagate(self, t0: float, r0: npt.ArrayLike, v0: npt.ArrayLike, t1: float, *, stm: bool = False,
                  events: bool = False,
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> PropagateResult:
        """Integrate a position and velocity to another time, in the propagator's coordinates.

        Parameters
        ----------
        t0 : float
            Initial time, s from the epoch.
        r0 : npt.ArrayLike
            Initial position, km.
        v0 : npt.ArrayLike
            Initial velocity, km/s.
        t1 : float
            Final time, s from the epoch; it may be before ``t0``.
        stm : bool, default False
            Also return the state transition matrix.
        events : bool, default False
            Also return the times of the model's events on the way, such as a density table's kinks.
        rtol : float, default 1e-12
            Relative tolerance.
        atol : float, default 1e-12
            Absolute tolerance.
        options : StepOptions | None, default None
            How the kernels step; by default :meth:`StepOptions.for_model`'s choice.

        Returns
        -------
        PropagateResult
            Position and velocity, then with ``stm`` the matrix ``d(r, v)(t1) / d(r, v)(t0)``, then with ``events`` the
            events' times in order.

        Raises
        ------
        ValueError
            If the propagator is averaged: mean elements go through :meth:`integrate`.
        RuntimeError
            If the integration fails.
        """
        if self.averaged:
            raise ValueError("averaged propagation is in mean elements: use integrate()")
        x0 = self.from_cartesian(r0, v0)
        x, phi, times = self._integrate(t0, x0, t1, stm, rtol, atol, options)
        r, v = self.to_cartesian(x)
        if not stm:
            return (r, v, times) if events else (r, v)
        if self.coordinates != "cartesian":
            phi = self._cartesian_jacobian(x) @ phi @ np.linalg.inv(self._cartesian_jacobian(x0))
        return (r, v, phi, times) if events else (r, v, phi)

    @overload
    def integrate(self, t0: float, x0: npt.ArrayLike, t1: float, *, stm: Literal[False] = False,
                  events: Literal[False] = False,
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> FloatArray: ...
    @overload
    def integrate(self, t0: float, x0: npt.ArrayLike, t1: float, *, stm: Literal[True], events: Literal[False] = False,
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> tuple[FloatArray,
                  FloatArray]: ...
    @overload
    def integrate(self, t0: float, x0: npt.ArrayLike, t1: float, *, stm: Literal[False] = False, events: Literal[True],
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> tuple[FloatArray,
                  list[float]]: ...
    @overload
    def integrate(self, t0: float, x0: npt.ArrayLike, t1: float, *, stm: Literal[True], events: Literal[True],
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> tuple[FloatArray,
                  FloatArray, list[float]]: ...
    @overload
    def integrate(self, t0: float, x0: npt.ArrayLike, t1: float, *, stm: bool = False, events: bool = False,
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> IntegrateResult: ...
    def integrate(self, t0: float, x0: npt.ArrayLike, t1: float, *, stm: bool = False, events: bool = False,
                  rtol: float = 1e-12, atol: float = 1e-12, options: StepOptions | None = None) -> IntegrateResult:
        """Integrate a state in the propagator's coordinates to another time.

        Parameters
        ----------
        t0 : float
            Initial time, s from the epoch.
        x0 : npt.ArrayLike
            Initial state.
        t1 : float
            Final time, s from the epoch; it may be before ``t0``.
        stm : bool, default False
            Also return the state transition matrix.
        events : bool, default False
            Also return the times of the model's events on the way, such as a density table's kinks.
        rtol : float, default 1e-12
            Relative tolerance.
        atol : float, default 1e-12
            Absolute tolerance.
        options : StepOptions | None, default None
            How the kernels step; by default :meth:`StepOptions.for_model`'s choice.

        Returns
        -------
        IntegrateResult
            The final state, then with ``stm`` the matrix ``dx(t1) / dx(t0)``, then with ``events`` the events' times in
            order.

        Raises
        ------
        RuntimeError
            If the integration fails.
        """
        x, phi, times = self._integrate(t0, x0, t1, stm, rtol, atol, options)
        if stm:
            return (x, phi, times) if events else (x, phi)
        return (x, times) if events else x

    def _integrate(self, t0: float, x0: npt.ArrayLike, t1: float, stm: bool, rtol: float, atol: float,
                   options: StepOptions | None) -> tuple[FloatArray, FloatArray, list[float]]:
        t0, t1 = float(t0), float(t1)
        o = options if options is not None else StepOptions.for_model(self.model)
        x = np.asarray(x0, dtype=float).copy()
        phi = np.eye(6)
        times: list[float] = []
        t = t0
        sign = 1.0 if t1 >= t0 else -1.0
        while True:
            a, b = self.segment(t if sign > 0 else t - 1e-9)
            end = min(t1, b) if sign > 0 else max(t1, a)
            p = None if not self.model.params else self.model.values(a, b)
            out = self.kernels.propagate(t, x, end, p, stm=stm, rtol=rtol, atol=atol, method=o.method,
                                         stm_rtol=o.stm_rtol, stm_atol=o.stm_atol, max_events=o.max_events,
                                         first_step=o.first_step, max_step=o.max_step,
                                         event_detection=o.event_detection, n_interior=o.n_interior,
                                         step_to_event=o.step_to_event)
            if isinstance(out, PropagationFailure):
                raise RuntimeError(f"propagation failed: {out.message}")
            x = out.x
            times += [float(te) for te in out.event_t]
            if stm:
                if out.variations is None:
                    raise RuntimeError("the kernels returned no state transition matrix")
                phi = out.variations.Phi @ phi
            t = end
            if t == t1:
                break
        return x, phi, times
