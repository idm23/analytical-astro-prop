"""Solar radiation pressure, with the Earth's (and optionally the Moon's) shadow, as
Orekit has it (``SolarRadiationPressure``, 13.1.9).

The acceleration on a spacecraft of radiation pressure coefficient ``Cr``, area
``A`` and mass ``m`` is

    a = nu (P_ref D_ref^2 / |d|^2) (Cr A / m) d / |d|,    d = r - r_sun,

with ``P_ref = 4.56e-6 N/m^2`` at ``D_ref = 149,597,870 km`` and ``nu`` the fraction of
the Sun's disk in view. ``nu`` comes from three angles seen from the spacecraft:
the separation of the Sun from the occulting body's centre, the body's apparent
radius toward the Sun (for the Earth, the WGS84 ellipsoid's limb in the plane of
the spacecraft, the centre and the Sun) and the Sun's apparent radius. In umbra
``nu = 0``, in full light 1, and in penumbra it is the part of the Sun's disk the
body's disk leaves uncovered. With more occulting bodies, Orekit's mutual eclipse
correction applies.

``nu`` is continuous but not smooth at the shadow's edges: a propagator restarts
where the spacecraft enters or leaves the penumbra and the umbra (the guards are
the angles' margins, Orekit's ``1e-10`` rad), reached by stepping to them. The
penumbra's overlap of two disks is Orekit's, evaluated without its cancellation
(:func:`_overlap_ratio`). Written
with ``hybrid_variational_compiler``'s functions, the same code is the NumPy model
and the compiled one, whose derivatives are exact.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, TypeAlias

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
from hybrid_variational_compiler import Node

from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, Value, number, step

if TYPE_CHECKING:
    from analytical_astro_prop.atmosphere import Ellipsoid
    from analytical_astro_prop.ephemerides import JPLEphemeris
    from analytical_astro_prop.frames import EarthOrientation
    from analytical_astro_prop.propagation import Model

#: ``(separation, occulting body's apparent radius, Sun's apparent radius)`` (rad).
Angles: TypeAlias = tuple[Value, Value, Value]

P_REF = 4.56e-6                 # N/m^2
D_REF = 149597870.0             # km
SUN_RADIUS = 695700.0           # km, IAU 2015 nominal (Orekit's Constants.SUN_RADIUS)
MOON_RADIUS = 1737.4            # km (Orekit's Constants.MOON_EQUATORIAL_RADIUS)
ANGULAR_MARGIN = 1.0e-10        # rad
_ALMOST0 = 2.2250738585072014e-308      # Precision.SAFE_MIN


def _dot(a: Sequence[Value], b: Sequence[Value]) -> Value:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[Value], b: Sequence[Value]) -> list[Value]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _sub(a: Sequence[Value], b: Sequence[Value]) -> list[Value]:
    return [x - y for x, y in zip(a, b, strict=True)]


def _norm(a: Sequence[Value]) -> Value:
    return hvc.sqrt(_dot(a, a))


def angle(a: Sequence[Value], b: Sequence[Value]) -> Value:
    """The angle between ``a`` and ``b``, accurate at every angle.

    Parameters
    ----------
    a : Sequence[Value]
        First vector.
    b : Sequence[Value]
        Second vector.

    Returns
    -------
    Value
        The angle, rad.
    """
    return hvc.atan2(_norm(_cross(a, b)), _dot(a, b))


def limb_point(p: Sequence[Value], s: Sequence[Value], a: Value, c: Value) -> list[Value]:
    """The point of the spheroid of equatorial radius ``a`` and polar radius ``c``
    (axis z, centred at the origin) where a line from ``p`` touches it, in the plane
    of ``p``, the centre and ``s``, on the side of ``s`` (Orekit's ``pointOnLimb``).

    Scaled by ``D = diag(a, a, c)`` the spheroid is the unit sphere, and planes and
    tangent lines stay planes and tangent lines: the tangent point from ``q = D^-1 p``
    in the plane of ``q`` and ``D^-1 s`` is ``q / |q|^2 + sqrt(|q|^2 - 1) / |q| w``,
    ``w`` the unit vector of that plane normal to ``q``, toward ``s``. (Orekit takes
    the tangent point nearer ``s``: the same one wherever ``s`` is behind the body,
    near its shadow. With ``p`` between the body and ``s``, in full light, the two
    are near equally far from ``s`` and Orekit's may be the other.)

    Parameters
    ----------
    p : Sequence[Value]
        The observer, in the occulting body's frame.
    s : Sequence[Value]
        The Sun, in the same frame.
    a : Value
        The spheroid's equatorial radius.
    c : Value
        The spheroid's polar radius.

    Returns
    -------
    list[Value]
        The point's coordinates.
    """
    d = (a, a, c)
    q = [pi / di for pi, di in zip(p, d, strict=True)]
    u = [si / di for si, di in zip(s, d, strict=True)]
    q2 = _dot(q, q)
    w = _sub([ui * q2 for ui in u], [qi * _dot(u, q) for qi in q])      # (q x u) x q
    k = hvc.sqrt(q2 - 1.0) / (hvc.sqrt(q2) * _norm(w))
    return [di * (qi / q2 + k * wi) for di, qi, wi in zip(d, q, w, strict=True)]


def limb_radius(p: Sequence[Value], s: Sequence[Value], a: Value, c: Value) -> Value:
    """The apparent radius (rad) of that spheroid seen from ``p`` toward ``s``: the
    angle at ``p`` between its centre and :func:`limb_point`.

    Parameters
    ----------
    p : Sequence[Value]
        The observer, in the occulting body's frame.
    s : Sequence[Value]
        The Sun, in the same frame.
    a : Value
        The spheroid's equatorial radius.
    c : Value
        The spheroid's polar radius.

    Returns
    -------
    Value
        The apparent radius.
    """
    return angle(_sub(p, limb_point(p, s, a, c)), p)


def occultation_angles(p: Sequence[Value], s: Sequence[Value], a: Value, c: Value,
                       sun_radius: Value = SUN_RADIUS) -> Angles:
    """``(separation, limb radius, Sun's apparent radius)`` seen from ``p`` (the
    occulting body's frame, centred on it), the Sun at ``s`` (Orekit's
    ``OccultationEngine.angles``).

    Parameters
    ----------
    p : Sequence[Value]
        The observer, in the occulting body's frame.
    s : Sequence[Value]
        The Sun, in the same frame.
    a : Value
        The spheroid's equatorial radius.
    c : Value
        The spheroid's polar radius.
    sun_radius : Value, default SUN_RADIUS
        The Sun's radius, in the same unit.

    Returns
    -------
    Angles
        The three angles, rad.
    """
    d = _sub(p, s)
    return angle(d, p), limb_radius(p, s, a, c), hvc.asin(sun_radius / _norm(d))


def _umbra(sep: Value, ro: Value, rs: Value) -> Value:
    """The umbra guard: in umbra where it is <= 0."""
    return sep - ro + rs - ANGULAR_MARGIN


def _penumbra(sep: Value, ro: Value, rs: Value) -> Value:
    """The penumbra guard: in shadow (umbra or penumbra) where it is < 0."""
    return sep - ro - rs + ANGULAR_MARGIN


def _u_minus_sin(u: Value) -> Value:
    """``u - sin(u)`` for ``u`` in ``[0, 2 pi]``, accurate to round-off of itself
    (below 0.5 by its series, where the difference would cancel)."""
    u2 = u * u
    series = 0.0
    for k in range(8, 0, -1):                    # u^3/3! - u^5/5! + ... - u^17/17!
        series = 1.0 / math.factorial(2 * k + 1) - u2 * series
    series = u * u2 * series
    if isinstance(u, Node):
        return hvc.where(u - 0.5, u - hvc.sin(u), series)
    return u - math.sin(u) if u >= 0.5 else series


def _segment(radius: Value, x: Value, h: Value) -> Value:
    """The area of the part of a disk of radius ``R`` beyond a chord at the signed
    distance ``x`` from its centre, of half-length ``h``: ``R^2 acos(x / R) - x h``,
    as ``R^2 (u - sin u) / 2``, ``u = 2 atan2(h, x)``."""
    return 0.5 * radius * radius * _u_minus_sin(2.0 * hvc.atan2(h, x))


def _overlap_ratio(sep: Value, ro: Value, rs: Value) -> Value:
    """The part of the Sun's disk (radius ``rs``) that a disk of radius ``ro`` at the
    separation ``sep`` leaves in view (Orekit's penumbra formula). Orekit takes each
    segment as a difference of two terms ~``ro h``, which at a near body (``ro`` ~ 1)
    cancel to ~``h^3 / ro``, losing five digits; here they are taken whole, and the
    chord's half-length from the Sun's side."""
    alpha1 = ((sep - ro) * (sep + ro) + rs * rs) / (2.0 * sep)    # Sun's centre to the chord
    alpha2 = sep - alpha1                                           # the body's centre to it
    h = hvc.sqrt(hvc.maximum(_ALMOST0, (rs - alpha1) * (rs + alpha1)))
    return 1.0 - (_segment(rs, alpha1, h) + _segment(ro, alpha2, h)) / (math.pi * rs * rs)


def masking_ratio(sep: Value, ro: Value, rs: Value) -> Value:
    """The part of the Sun's disk in view past one body (Orekit's ``maskingRatio``).

    Parameters
    ----------
    sep : Value
        Angle between the body's centre and the Sun's.
    ro : Value
        The body's apparent radius.
    rs : Value
        The Sun's apparent radius.

    Returns
    -------
    Value
        One in full light, zero in full shadow.
    """
    umbra, penumbra = _umbra(sep, ro, rs), _penumbra(sep, ro, rs)
    if not isinstance(umbra, Node) and not isinstance(penumbra, Node):
        if umbra <= 0.0:
            return 0.0
        if penumbra < 0.0:
            return number(_overlap_ratio(sep, ro, rs))
        return 1.0
    return hvc.where(-_umbra(sep, ro, rs), 0.0,
                     hvc.where(_penumbra(sep, ro, rs), 1.0, _overlap_ratio(sep, ro, rs)))


def _floats(a: FloatArray) -> list[float]:
    return [float(x) for x in a]


class RadiationSpacecraft(Protocol):
    """A spacecraft's radiation pressure: ``Cr A / m`` (m^2/kg)."""

    @property
    def coefficient(self) -> float:
        """Radiation pressure coefficient times area over mass, m^2/kg."""
        ...


class IsotropicRadiation:
    """A spacecraft whose radiation pressure is the same from any direction: ``area``
    (m^2), radiation pressure coefficient ``cr``, ``mass`` (kg)."""

    def __init__(self, area: float, cr: float, mass: float) -> None:
        self.area, self.cr, self.mass = area, cr, mass

    @property
    def coefficient(self) -> float:
        """``Cr A / m`` (m^2/kg)."""
        return self.cr * self.area / self.mass


class SolarRadiationPressure:
    """Solar radiation pressure on ``spacecraft``, shadowed by the Earth (the
    ``ellipsoid``, WGS84 by default) and by ``occulting`` bodies of the ephemeris
    (spheres, such as ``("moon",)``). A force model (needs the propagator's epoch)."""

    def __init__(self, spacecraft: RadiationSpacecraft, ephemeris: "JPLEphemeris | None" = None,
                 ellipsoid: "Ellipsoid | None" = None, occulting: Iterable[str] = (),
                 radii: Mapping[str, float] | None = None) -> None:
        from analytical_astro_prop.atmosphere import WGS84
        self.spacecraft = spacecraft
        self._ephemeris = ephemeris
        self.ellipsoid = ellipsoid or WGS84
        self.occulting = tuple(occulting)
        self.radii = {"moon": MOON_RADIUS, **(radii or {})}

    @property
    def ephemeris(self) -> "JPLEphemeris":
        """The ephemeris the Sun comes from, DE440 unless one was given."""
        if self._ephemeris is None:
            from analytical_astro_prop.ephemerides import de440
            self._ephemeris = de440()
        return self._ephemeris

    # -------------------------------------------------------------- the model

    def _engines(self, r: Sequence[Value], rb: Sequence[Value], sun: Sequence[Value], sunb: Sequence[Value],
                 bodies: Sequence[Sequence[Value]]) -> list[Angles]:
        """``[(separation, limb radius, Sun radius), ...]``: the Earth first (in its own
        frame), then each occulting body (a sphere, centred on it)."""
        e = self.ellipsoid
        out = [occultation_angles(rb, sunb, e.a, e.a * e.g)]
        for name, b in zip(self.occulting, bodies, strict=True):
            radius = self.radii[name]
            out.append(occultation_angles(_sub(r, b), _sub(sun, b), radius, radius))
        return out

    def lighting_ratio(self, r: Sequence[Value], rb: Sequence[Value], sun: Sequence[Value], sunb: Sequence[Value],
                       bodies: Sequence[Sequence[Value]] = ()) -> Value:
        """The part of the Sun's disk in view (Orekit's ``getLightingRatio``), from the
        positions of the spacecraft and the Sun (GCRF, and the Earth's frame) and of
        the other occulting bodies (GCRF).

        Parameters
        ----------
        r : Sequence[Value]
            The spacecraft's position, km, GCRF.
        rb : Sequence[Value]
            The spacecraft's position, Earth-fixed.
        sun : Sequence[Value]
            The Sun's position, km, GCRF.
        sunb : Sequence[Value]
            The Sun's position, Earth-fixed.
        bodies : Sequence[Sequence[Value]], default ()
            Positions of the other occulting bodies, km, GCRF.

        Returns
        -------
        Value
            One in full light, zero in full shadow.
        """
        angles = self._engines(r, rb, sun, sunb, bodies)
        alpha_sun2 = angles[0][2] * angles[0][2]
        masks = [masking_ratio(*a) for a in angles]
        n = len(angles)
        result = sum(masks) - (n - 1)
        for i in range(n):
            for j in range(i + 1, n):
                # the j-th body over the i-th's disk (Orekit: OccultationEngine of the
                # i-th body's centre, of its equatorial radius, behind the j-th)
                r_i = self.ellipsoid.a if i == 0 else self.radii[self.occulting[i - 1]]
                ci = [0.0, 0.0, 0.0] if i == 0 else bodies[i - 1]
                r_j = self.radii[self.occulting[j - 1]]
                cj = bodies[j - 1]
                aij = occultation_angles(_sub(r, cj), _sub(ci, cj), r_j, r_j, r_i)
                corr = (1.0 - masking_ratio(*aij)) * aij[2] * aij[2] / alpha_sun2
                result = result - _when_penumbra(angles[j], corr)
        return _unless_umbra(angles, result)

    def acceleration_from(self, r: Sequence[Value], sun: Sequence[Value], nu: Value) -> list[Value]:
        """The acceleration (km/s^2) at ``r`` with the Sun at ``sun`` (GCRF) and the
        lighting ratio ``nu``.

        Parameters
        ----------
        r : Sequence[Value]
            The spacecraft's position, km, GCRF.
        sun : Sequence[Value]
            The Sun's position, km, GCRF.
        nu : Value
            The lighting ratio.

        Returns
        -------
        list[Value]
            The acceleration's components.
        """
        d = _sub(r, sun)
        r2 = _dot(d, d)
        # nu P D^2 / |d|^2 (N/m^2) x Cr A / m (m^2/kg): m/s^2, so 1e-3 km/s^2
        k = nu * (P_REF * D_REF * D_REF * 1e-3 * self.spacecraft.coefficient) / (r2 * hvc.sqrt(r2))
        return [k * di for di in d]

    # -------------------------------------------------------------- NumPy

    def positions(self, epoch: Epoch,
                  orientation: "EarthOrientation | None" = None) -> tuple[FloatArray, FloatArray, list[FloatArray]]:
        """``(sun, M, bodies)``: the Sun (GCRF), the GCRF-to-ITRF rotation and the other
        occulting bodies at ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.
        orientation : EarthOrientation | None, default None
            The Earth's orientation; by default from the data directory.

        Returns
        -------
        tuple[FloatArray, FloatArray, list[FloatArray]]
            The three, in that order.
        """
        from analytical_astro_prop.frames import EarthOrientation
        rotation = (orientation or EarthOrientation()).gcrf_to_itrf(epoch)
        sun = self.ephemeris.geocentric("sun", epoch)
        return sun, rotation, [self.ephemeris.geocentric(b, epoch) for b in self.occulting]

    def lighting(self, r: npt.ArrayLike, epoch: Epoch, orientation: "EarthOrientation | None" = None) -> float:
        """The lighting ratio at ``r`` (GCRF) at ``epoch``. NumPy.

        Parameters
        ----------
        r : npt.ArrayLike
            The spacecraft's position, km, GCRF.
        epoch : Epoch
            The instant.
        orientation : EarthOrientation | None, default None
            The Earth's orientation; by default from the data directory.

        Returns
        -------
        float
            One in full light, zero in full shadow.
        """
        sun, rotation, bodies = self.positions(epoch, orientation)
        rv = np.asarray(r, float)
        return number(self.lighting_ratio(_floats(rv), _floats(rotation @ rv), _floats(sun), _floats(rotation @ sun),
                                          [_floats(b) for b in bodies]))

    def acceleration(self, r: npt.ArrayLike, epoch: Epoch,
                     orientation: "EarthOrientation | None" = None) -> FloatArray:
        """The acceleration in NumPy, for checks.

        Parameters
        ----------
        r : npt.ArrayLike
            The spacecraft's position, km, GCRF.
        epoch : Epoch
            The instant.
        orientation : EarthOrientation | None, default None
            The Earth's orientation; by default from the data directory.

        Returns
        -------
        FloatArray
            Acceleration, km/s^2, GCRF.
        """
        sun, _, _ = self.positions(epoch, orientation)
        nu = self.lighting(r, epoch, orientation)
        return np.array([number(x) for x in self.acceleration_from(_floats(np.asarray(r, float)), _floats(sun), nu)])

    # -------------------------------------------------------------- on a graph

    def on_graph(self, model: "Model") -> list[int]:
        """Record the radiation pressure, shadows included: the force model's interface to a propagator.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.

        Returns
        -------
        list[int]
            The acceleration's three components, as steps.
        """
        from analytical_astro_prop.atmosphere import _mv, _nodes, earth_fixed
        g = model.graph
        rotation, _ = earth_fixed(model)
        r = _nodes(g, model.r)
        sun = _nodes(g, self.ephemeris.on_graph(model, "sun"))
        rb, sunb = _mv(rotation, r), _mv(rotation, sun)
        bodies = [_nodes(g, self.ephemeris.on_graph(model, b)) for b in self.occulting]
        for sep, ro, rs in self._engines(r, rb, sun, sunb, bodies):
            model.add_event(step(g, _umbra(sep, ro, rs)))
            model.add_event(step(g, _penumbra(sep, ro, rs)))
        nu = self.lighting_ratio(r, rb, sun, sunb, bodies)
        return [step(g, ai) for ai in self.acceleration_from(r, sun, nu)]


def _when_penumbra(angles: Angles, value: Value) -> Value:
    """``value`` where ``angles`` put the spacecraft in that body's shadow (its
    masking ratio is not 1), else 0."""
    c = _penumbra(*angles)
    if not isinstance(c, Node):
        return value if c < 0.0 else 0.0
    return hvc.where(c, 0.0, value)


def _unless_umbra(angles: Sequence[Angles], value: Value) -> Value:
    """0 in any body's umbra, else ``value``."""
    for a in angles:
        c = _umbra(*a)
        if not isinstance(c, Node):
            if c <= 0.0:
                return 0.0
        else:
            value = hvc.where(-c, 0.0, value)
    return value
