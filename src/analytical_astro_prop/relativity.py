"""Relativistic corrections to an Earth orbiter's acceleration, as Orekit has them
(13.1.9): the three terms of the IERS Conventions (2010), equation 10.12, each its
own force model.

- :class:`Schwarzschild` (Orekit's ``Relativity``): the Earth's mass,

      a = mu / (c^2 r^3) [(4 mu / r - v^2) r + 4 (r . v) v].

- :class:`LenseThirring` (``LenseThirringRelativity``): the Earth's rotation, its
  angular momentum per unit mass ``J`` (9.8e8 m^2/s, Orekit's value) along the pole
  of the ITRF,

      a = 2 mu / (c^2 r^3) [3 (r . J) / r^2 (r x v) + v x J].

- :class:`DeSitter` (``DeSitterRelativity``): the geodesic precession of the Earth's
  frame about the Sun, with ``R`` and ``V`` the Earth's position and velocity
  relative to the Sun and ``mu_sun`` from the ephemeris,

      a = -3 mu_sun / (c^2 R^3) (V x R) x v.

``r`` and ``v`` are in the GCRF. The pole and the Sun are steps of the propagator's
graph, so the Jacobians are exact. Written with ``hybrid_variational_compiler``'s
functions, the same code is the NumPy model and the compiled one.

Orekit's de Sitter term (13.1 to its development branch) takes ``V x R`` in the
Sun's inertially oriented frame (its equator, from the IAU pole) and crosses it
with ``v`` in the propagation frame, mixing the two. The term is the Coriolis
acceleration ``2 Omega x v`` of the geodesic precession, 19.2 mas/yr about the
ecliptic's pole; Orekit's turns about an axis 7 degrees from the GCRF's pole
instead, 28 degrees from the ecliptic's (over 5 days of GEO, 3 cm apart; over 30,
18 cm). :class:`DeSitter` takes both in the GCRF; ``orekit_frame=True`` reproduces
Orekit's, for the comparison.

The Sun's velocity is the time derivative of its position on the graph, per
second of ``t``; Orekit's is per second of TDB, 3e-10 of it apart.
"""

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt

from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, Value, number, step

if TYPE_CHECKING:
    from analytical_astro_prop.ephemerides import JPLEphemeris
    from analytical_astro_prop.frames import EarthOrientation
    from analytical_astro_prop.propagation import Model

C = 299792.458                  # km/s
J_EARTH = 9.8e2                 # km^2/s (Orekit: 9.8e8 m^2/s)


def _sun_frame() -> FloatArray:
    """Rows: the axes of Orekit's Sun inertially oriented frame in the ICRF (Z the IAU
    pole, RA 286.13, Dec 63.87 deg; X its node on the ICRF equator, K x pole)."""
    ra, dec = math.radians(286.13), math.radians(63.87)
    z = np.array([math.cos(ra) * math.cos(dec), math.sin(ra) * math.cos(dec), math.sin(dec)])
    x = np.cross([0.0, 0.0, 1.0], z)
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(z, x), z])


SUN_FRAME = _sun_frame()


def _dot(a: Sequence[Value], b: Sequence[Value]) -> Value:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[Value], b: Sequence[Value]) -> list[Value]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _floats(a: Iterable[Value]) -> FloatArray:
    return np.array([number(x) for x in a])


def _numbers(a: npt.ArrayLike) -> list[Value]:
    return [float(x) for x in np.asarray(a, float)]


class Schwarzschild:
    """The Earth's (``mu``, km^3/s^2) Schwarzschild term. A force model."""

    def __init__(self, mu: float) -> None:
        self.mu = mu

    def acceleration_of(self, r: Sequence[Value], v: Sequence[Value]) -> list[Value]:
        r2 = _dot(r, r)
        rn = hvc.sqrt(r2)
        k = self.mu / (r2 * rn * (C * C))
        a, b = 4 * self.mu / rn - _dot(v, v), 4 * _dot(r, v)
        return [k * (a * ri + b * vi) for ri, vi in zip(r, v, strict=True)]

    def acceleration(self, r: npt.ArrayLike, v: npt.ArrayLike) -> FloatArray:
        """NumPy, for checks."""
        return _floats(self.acceleration_of(_numbers(r), _numbers(v)))

    def on_graph(self, model: "Model") -> list[int]:
        from analytical_astro_prop.atmosphere import _nodes
        g = model.graph
        return [step(g, a) for a in self.acceleration_of(_nodes(g, model.r), _nodes(g, model.v))]


class LenseThirring:
    """The Lense-Thirring term of the Earth (``mu``, km^3/s^2) turning about the ITRF
    pole, with angular momentum per unit mass ``J`` (km^2/s). A force model (needs
    the propagator's epoch)."""

    def __init__(self, mu: float, angular_momentum: float = J_EARTH) -> None:
        self.mu, self.angular_momentum = mu, angular_momentum

    def acceleration_of(self, r: Sequence[Value], v: Sequence[Value], pole: Sequence[Value]) -> list[Value]:
        """``pole``: the ITRF's +Z axis in the GCRF."""
        j = [self.angular_momentum * p for p in pole]
        r2 = _dot(r, r)
        k = 2 * self.mu / (r2 * hvc.sqrt(r2) * (C * C))
        b = 3 * _dot(r, j) / r2
        return [k * (b * h + w) for h, w in zip(_cross(r, v), _cross(v, j), strict=True)]

    def acceleration(self, r: npt.ArrayLike, v: npt.ArrayLike, epoch: Epoch,
                     orientation: "EarthOrientation | None" = None) -> FloatArray:
        """NumPy, for checks."""
        from analytical_astro_prop.frames import EarthOrientation
        pole = (orientation or EarthOrientation()).gcrf_to_itrf(epoch)[2]
        return _floats(self.acceleration_of(_numbers(r), _numbers(v), _numbers(pole)))

    def on_graph(self, model: "Model") -> list[int]:
        from analytical_astro_prop.atmosphere import _nodes, earth_fixed
        g = model.graph
        rotation, _ = earth_fixed(model)
        return [step(g, a) for a in self.acceleration_of(_nodes(g, model.r), _nodes(g, model.v), rotation[2])]


class DeSitter:
    """The de Sitter (geodesic) term, from the Sun of ``ephemeris`` (default DE440).
    A force model (needs the propagator's epoch). ``orekit_frame``: Orekit's mixed
    frames (see the module's notes)."""

    def __init__(self, ephemeris: "JPLEphemeris | None" = None, mu_sun: float | None = None,
                 orekit_frame: bool = False) -> None:
        from analytical_astro_prop.ephemerides import de440
        self.ephemeris = ephemeris or de440()
        self.mu_sun = self.ephemeris.gm("sun") if mu_sun is None else mu_sun
        self.orekit_frame = orekit_frame

    def acceleration_of(self, v: Sequence[Value], sun: Sequence[Value], sun_velocity: Sequence[Value]) -> list[Value]:
        """``sun``, ``sun_velocity``: the Sun's geocentric position and velocity (GCRF);
        the Earth's relative to the Sun are their negatives, and ``V x R`` is theirs."""
        d2 = _dot(sun, sun)
        k = -3 * self.mu_sun / (d2 * hvc.sqrt(d2) * (C * C))
        w = _cross(sun_velocity, sun)
        if self.orekit_frame:
            w = [_dot(_numbers(row), w) for row in SUN_FRAME]
        return [k * x for x in _cross(w, v)]

    def acceleration(self, v: npt.ArrayLike, epoch: Epoch) -> FloatArray:
        """NumPy, for checks."""
        eph = self.ephemeris
        return _floats(self.acceleration_of(_numbers(v), _numbers(eph.geocentric("sun", epoch)),
                                            _numbers(eph.geocentric_velocity("sun", epoch))))

    def on_graph(self, model: "Model") -> list[int]:
        from analytical_astro_prop.atmosphere import _nodes
        g = model.graph
        sun = self.ephemeris.on_graph(model, "sun")
        sun_velocity = [g.gradient(s, ["t"])[0] for s in sun]
        return [step(g, a) for a in self.acceleration_of(_nodes(g, model.v), _nodes(g, sun), _nodes(g, sun_velocity))]
