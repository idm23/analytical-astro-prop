"""Accelerations as SymPy vectors.

A force model is a function of the position (a SymPy 3-vector, whose entries may be
symbols or expressions in other states, such as the equinoctial elements) and its
parameters (numbers or SymPy symbols, so a problem can vary them). Conservative forces
are written as potentials and differentiated, so the acceleration is the exact
gradient of the potential, and its Jacobian is exact too.

A force model for :class:`~analytical_astro_prop.propagation.Propagator` has
``on_graph(model)``, which records its acceleration on the
:class:`~analytical_astro_prop.propagation.Model`'s ``hybrid_variational_compiler``
graph.
"""

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Self

import numpy as np
import sympy as sp

from analytical_astro_prop.constants import Body, CanonicalUnits
from analytical_astro_prop.types import FloatArray, Scalar, VectorLike

if TYPE_CHECKING:
    from analytical_astro_prop.propagation import Model


def components(v: VectorLike) -> list[sp.Expr]:
    """The components of a 3-vector as SymPy expressions.

    Parameters
    ----------
    v : VectorLike
        The vector, as a Matrix or a sequence.

    Returns
    -------
    list[sp.Expr]
        The three components.
    """
    return sp.Matrix(v).flat()


def norm(r: VectorLike) -> sp.Expr:
    """Euclidean length of a 3-vector as a SymPy expression.

    Parameters
    ----------
    r : VectorLike
        The vector, as a Matrix or a sequence.

    Returns
    -------
    sp.Expr
        The length.
    """
    return sp.sqrt(sp.Add(*(x ** 2 for x in components(r))))


def _gradient_at(potential: Callable[[sp.Matrix], Scalar], r: VectorLike) -> sp.Matrix:
    """The gradient of ``potential(X)`` at the position ``r``: differentiated in plain
    symbols, then evaluated at ``r`` (which may be any expressions)."""
    xyz = sp.symbols("_X _Y _Z", real=True)
    potential_x = potential(sp.Matrix(xyz))
    grad = sp.Matrix([sp.diff(potential_x, x) for x in xyz])
    return sp.Matrix(grad.xreplace(dict(zip(xyz, components(r), strict=True))))


def point_mass(r: VectorLike, mu: Scalar) -> sp.Matrix:
    """``-mu r / |r|^3``.

    Parameters
    ----------
    r : VectorLike
        Position.
    mu : Scalar
        Gravitational parameter.

    Returns
    -------
    sp.Matrix
        The acceleration.
    """
    r = sp.Matrix(r)
    return sp.Matrix(-mu * r / norm(r) ** 3)


def zonal_potential(r: VectorLike, mu: Scalar, radius: Scalar, zonals: Mapping[int, Scalar]) -> Scalar:
    """The zonal harmonics' part of the gravity potential (the acceleration is its
    gradient): ``-(mu/r) sum_n J_n (R/r)^n P_n(z/r)``, ``J`` as ``{n: J_n}``.

    Parameters
    ----------
    r : VectorLike
        Position.
    mu : Scalar
        Gravitational parameter.
    radius : Scalar
        The body's reference radius.
    zonals : Mapping[int, Scalar]
        Zonal coefficients by degree.

    Returns
    -------
    Scalar
        The potential.
    """
    rn = norm(r)
    s = components(r)[2] / rn
    return -mu / rn * sum(Jn * (radius / rn) ** n * sp.legendre(n, s) for n, Jn in zonals.items())


def zonal(r: VectorLike, mu: Scalar, radius: Scalar, zonals: Mapping[int, Scalar]) -> sp.Matrix:
    """The acceleration of the zonal harmonics ``J`` (``{n: J_n}``) at ``r``.

    Parameters
    ----------
    r : VectorLike
        Position.
    mu : Scalar
        Gravitational parameter.
    radius : Scalar
        The body's reference radius.
    zonals : Mapping[int, Scalar]
        Zonal coefficients by degree.

    Returns
    -------
    sp.Matrix
        The acceleration.
    """
    return _gradient_at(lambda xyz: zonal_potential(xyz, mu, radius, zonals), r)


class SympyForce:
    """A force model from a SymPy acceleration ``accel(t, r, v)`` (``r`` and ``v``
    SymPy 3-vectors, ``t`` a symbol), recorded onto the propagator's graph."""

    def __init__(self, accel: Callable[[sp.Symbol, sp.Matrix, sp.Matrix], VectorLike]) -> None:
        self.accel = accel

    def on_graph(self, model: "Model") -> list[int]:
        """Record the SymPy acceleration at the model's time, position and velocity.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.

        Returns
        -------
        list[int]
            The acceleration's three components, as steps.
        """
        graph, t, r, v = model.graph, model.t, model.r, model.v
        ts = sp.Symbol("_t", real=True)
        rs = sp.symbols("_x _y _z", real=True)
        vs = sp.symbols("_vx _vy _vz", real=True)
        a = self.accel(ts, sp.Matrix(rs), sp.Matrix(vs))
        mapping = {ts: t, **dict(zip(rs, r, strict=True)), **dict(zip(vs, v, strict=True))}
        return [graph.from_sympy(sp.sympify(c), symbols=mapping) for c in a]


class Gravity:
    """A body's gravity: a point mass ``mu`` and, optionally, zonal harmonics.

    ``mu``, ``radius`` and the ``J`` values may be numbers or SymPy symbols. Use
    :meth:`of` to take them from a :class:`~analytical_astro_prop.constants.Body`."""

    def __init__(self, mu: Scalar, radius: Scalar | None = None, zonals: Mapping[int, Scalar] | None = None) -> None:
        self.mu, self.radius, self.J = mu, radius, dict(zonals or {})
        if self.J and radius is None:
            raise ValueError("zonal harmonics need the body's reference radius")

    @classmethod
    def of(cls, body: Body, degree: int = 2, units: CanonicalUnits | None = None) -> Self:
        """``body``'s gravity to zonal ``degree`` (1 for a point mass), in canonical
        ``units`` if given (``mu = 1``).

        Parameters
        ----------
        body : Body
            The central body.
        degree : int, default 2
            Highest zonal degree to keep.
        units : CanonicalUnits | None, default None
            Canonical units to express it in.

        Returns
        -------
        Self
            The gravity model.
        """
        mu, radius = body.mu, body.radius
        if units is not None:
            mu, radius = 1.0, body.radius / units.length
        return cls(mu, radius, body.zonals(degree) if degree >= 2 else {})

    def potential(self, r: VectorLike) -> Scalar:
        """The potential ``V`` (the acceleration is ``grad V``).

        Parameters
        ----------
        r : VectorLike
            Position.

        Returns
        -------
        Scalar
            The potential.
        """
        potential = self.mu / norm(r)
        if self.J and self.radius is not None:
            potential = potential + zonal_potential(r, self.mu, self.radius, self.J)
        return potential

    def perturbation(self, r: VectorLike) -> sp.Matrix:
        """The acceleration beyond the point mass (zero vector without harmonics).

        Parameters
        ----------
        r : VectorLike
            Position.

        Returns
        -------
        sp.Matrix
            The acceleration.
        """
        if not self.J or self.radius is None:
            return sp.zeros(3, 1)
        return zonal(r, self.mu, self.radius, self.J)

    def acceleration(self, r: VectorLike) -> sp.Matrix:
        """The whole acceleration, point mass and harmonics.

        Parameters
        ----------
        r : VectorLike
            Position.

        Returns
        -------
        sp.Matrix
            The acceleration.
        """
        return point_mass(r, self.mu) + self.perturbation(r)

    def on_graph(self, model: "Model") -> list[int]:
        """The acceleration on a :class:`~analytical_astro_prop.propagation.Model`'s
        graph (a force model for :class:`~analytical_astro_prop.propagation.Propagator`).
        The zonal harmonics are taken about the propagation frame's pole. In orbital
        elements the propagator integrates the point mass, and this records the rest.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.

        Returns
        -------
        list[int]
            The acceleration's three components, as steps.
        """
        if model.central(self.mu):
            if not self.J:
                return [model.graph.zero] * 3
            return SympyForce(lambda t, r, v: self.perturbation(r)).on_graph(model)
        return SympyForce(lambda t, r, v: self.acceleration(r)).on_graph(model)


def rtn_basis(r: VectorLike, v: VectorLike) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """The radial / transverse / normal unit vectors ``(i_r, i_t, i_n)`` of the orbit
    through ``(r, v)``: ``i_r`` along ``r``, ``i_n`` along ``r x v``, ``i_t = i_n x i_r``.

    Parameters
    ----------
    r : VectorLike
        Position.
    v : VectorLike
        Velocity.

    Returns
    -------
    tuple[sp.Matrix, sp.Matrix, sp.Matrix]
        The three unit vectors.
    """
    r, v = sp.Matrix(r), sp.Matrix(v)
    ir = r / norm(r)
    hv = r.cross(v)
    i_n = hv / norm(hv)
    return ir, i_n.cross(ir), i_n


def numeric(exprs: Iterable[sp.Basic | float], symbols: Iterable[sp.Symbol]) -> Callable[..., FloatArray]:
    """A NumPy function of ``symbols`` (a flat sequence) giving ``exprs`` (a sequence or
    a Matrix) as a float array, compiled with common subexpressions shared.

    Parameters
    ----------
    exprs : Iterable[sp.Basic | float]
        The expressions.
    symbols : Iterable[sp.Symbol]
        The function's arguments, in order.

    Returns
    -------
    Callable[..., FloatArray]
        The function. Its output has the shape of ``exprs``.
    """
    fn = sp.lambdify(list(symbols), list(exprs), modules="numpy", cse=True)
    return lambda *args: np.asarray(fn(*args), dtype=float)
