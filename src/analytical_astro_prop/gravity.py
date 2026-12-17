"""Gravity fields: spherical harmonics, their files, and their exact derivatives.

A :class:`Field` holds fully normalized coefficients ``C_nm, S_nm`` with the body's
``mu`` and reference ``radius`` (km), and optional time-dependent terms (secular
trends and periodic terms, as in EIGEN-6S, possibly valid over spans of time, as
in ICGEM 2.0 files). :func:`read` reads the ICGEM, SHM, EGM, SHA and GRGS formats,
gzip or Unix-compress (``.Z``) compressed or not, as Orekit's readers do.

The potential is evaluated with the normalized Cunningham recursion, in
Cartesian coordinates of the body-fixed frame:

    U = (mu / R) sum_nm (C_nm V_nm + S_nm W_nm)

    V_00 = R / r
    V_mm = c_m (x R / r^2 V_m-1,m-1 - y R / r^2 W_m-1,m-1)       (W likewise)
    V_nm = a_nm z R / r^2 V_n-1,m - b_nm R^2 / r^2 V_n-2,m

which has no singularity at the poles. Its derivatives are sums of the same kind
one degree up: ``dV_nm/dz`` is a multiple of ``V_n+1,m``, and ``dV_nm/dx``,
``dV_nm/dy`` combine ``V_n+1,m+1`` and ``V_n+1,m-1`` (Cunningham 1970; Montenbruck
& Gill eq. 3.33, here normalized). So the acceleration is a sum over degree
``N + 1`` and its Jacobian a sum over ``N + 2``, each with coefficients that are
fixed linear maps of ``C, S`` (:func:`derivative`): exact, with one recursion for
all of them. A :class:`GravityField` force compiles this into C behind
``hybrid_variational_compiler`` externs, so that the propagator's Jacobian and
state transition matrix use the exact Hessian of the potential.
"""

import functools
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import numpy.typing as npt

from analytical_astro_prop.harmonics.compiled import CompiledField
from analytical_astro_prop.harmonics.evaluation import acceleration, derivative, hessian, potential, third
from analytical_astro_prop.harmonics.field import JULIAN_YEAR, Field, TimeTerm, period_of
from analytical_astro_prop.harmonics.files import GravityFormat, eigen6s, read
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray

if TYPE_CHECKING:
    from analytical_astro_prop.frames import EarthOrientation
    from analytical_astro_prop.propagation import Model

#: The field, its files and its NumPy evaluation are part of this module's interface.
__all__ = ["Field", "GravityField", "GravityFormat", "TimeTerm", "acceleration", "derivative", "eigen6s", "hessian",
           "potential", "read", "third"]


class GravityField:
    """A spherical-harmonics gravity field as a force model.

    ``field`` (a :class:`Field`) is truncated to ``degree`` and ``order``. With
    ``central`` (the default) the ``C_00`` term, the point mass with the field's own
    ``mu``, is included, so the field is the whole gravity of its body. The field is
    fixed in the body's frame: ``orientation`` gives its rotation from the
    propagation frame (default: the Earth's, GCRF to ITRF; ``None`` for a field fixed
    in the propagation frame). Time-dependent terms enter with their exact time
    functions; their spans' bounds become segment breakpoints.
    """

    def __init__(self, field: Field, degree: int | None = None, order: int | None = None, central: bool = True,
                 orientation: "EarthOrientation | Literal['earth'] | None" = "earth") -> None:
        if degree is not None:
            field = field.truncated(degree, order)
        c_nm = field.C.copy()
        if not central:
            c_nm[0, 0] = 0.0
        self.field = replace(field, C=c_nm)
        if orientation == "earth":
            from analytical_astro_prop.frames import EarthOrientation
            orientation = EarthOrientation()
        self.orientation = orientation
        self.evaluator = CompiledField([(self.field.C, self.field.S)] +
                                    [(t.C, t.S) for t in self.field.terms],
                                    self.field.mu, self.field.radius)

    def acceleration_body(self, r: npt.ArrayLike, epoch: Epoch | None = None) -> FloatArray:
        """The body-fixed acceleration in NumPy, for checks.

        Parameters
        ----------
        r : npt.ArrayLike
            Body-fixed position, km.
        epoch : Epoch | None, default None
            The instant, for time-dependent terms.

        Returns
        -------
        FloatArray
            Acceleration, km/s^2.
        """
        return acceleration(self.field, r, epoch)

    @functools.cached_property
    def _noncentral(self) -> "GravityField":
        """The same field without its point mass."""
        return GravityField(self.field, central=False, orientation=self.orientation)

    def on_graph(self, model: "Model") -> list[int]:
        """Record the field's acceleration: the force model's interface to a propagator.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.

        Returns
        -------
        list[int]
            The acceleration's three components, as steps. In orbital elements the point mass is left out, as the
            propagator integrates it.
        """
        from analytical_astro_prop.frames import _dot
        if self.field.C[0, 0] != 0 and model.central(self.field.mu):
            return self._noncentral.on_graph(model)
        g = model.graph
        if self.orientation is not None:
            rotation = self.orientation.on_graph(model)
            rb = [_dot(g, rotation[i], model.r) for i in range(3)]
        else:
            rotation, rb = None, list(model.r)
        ext = self.evaluator.externs
        acc = [g.call(ext[0, j], rb) for j in range(3)]
        for k, term in enumerate(self.field.terms, start=1):
            f = self._time_function(model, term, f"_{self.evaluator.prefix}span{k}")
            for j in range(3):
                acc[j] = g.add(acc[j], g.mul(f, g.call(ext[k, j], rb)))
        if rotation is None:
            return acc
        return [_dot(g, [rotation[0][i], rotation[1][i], rotation[2][i]], acc) for i in range(3)]

    def _time_function(self, model: "Model", term: TimeTerm, name: str) -> int:
        g = model.graph
        epoch = model.require_epoch("a time-dependent gravity field")
        since = g.add(model.t, g.const(epoch - term.reference))      # s since reference
        if term.kind == "const":
            f = g.one
        elif term.kind == "trend":
            f = g.mul(since, g.const(1.0 / JULIAN_YEAR))
        else:
            arg = g.mul(since, g.const(2 * math.pi / period_of(term)))
            f = g.unary("cos" if term.kind == "cos" else "sin", arg)
        if term.start is None and term.end is None:
            return f
        for e in (term.start, term.end):
            if e is not None:
                model.add_breakpoint(e - epoch)
        (on,) = model.segment_data(name, 1, lambda a, b, t=term: [
            1.0 if _inside(t, epoch + (a + b) / 2) else 0.0])
        return g.mul(on, f)


def _inside(term: TimeTerm, epoch: Epoch) -> bool:
    return (term.start is None or not epoch < term.start) and (term.end is None or epoch < term.end)
