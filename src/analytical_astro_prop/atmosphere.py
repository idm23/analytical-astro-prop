"""Atmospheric drag: the force, spacecraft, geodetic coordinates and density models.

:class:`Drag` is ``a = 1/2 rho (Cd A / m) |v_r| v_r`` with ``v_r`` the velocity
relative to the air, which turns with the Earth: its velocity at ``r`` is the time
derivative of the ITRF-to-GCRF rotation applied to the fixed ITRF point,
``v_air = dM^T/dt (M r)``, taken exactly on the graph (Earth rotation, its
variation, precession-nutation and polar motion). Orekit instead turns the air at
``Omega (1 - LOD / 86400)`` with the IERS length-of-day column; the two differ by
about 2e-9 of the air's speed (2e-10 of the drag), the LOD column against the
rate of the interpolated UT1.

The density models are written once, with ``hybrid_variational_compiler``'s
functions (``exp``, ``sqrt``, ``where`` ...), which act on numbers and on graph
nodes alike: the same code is the NumPy model for checks and the compiled one,
whose derivatives, through altitude-table lookups and the geodetic iteration, are
exact. Densities are in kg/m^3, heights in km.

- :class:`SimpleExponential`: ``rho0 exp((h0 - h) / H)`` in geodetic height.
- :class:`HarrisPriester`: the modified Harris-Priester model (Montenbruck & Gill
  3.5.2), with its diurnal bulge following the Sun 30 degrees east.
- :class:`~analytical_astro_prop.nrlmsise00.NRLMSISE00`: NRLMSISE-00 with CSSI space
  weather (its own module).
"""

import math
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Protocol, TypeAlias, overload, runtime_checkable

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
from hybrid_variational_compiler import Node

from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, Value

if TYPE_CHECKING:
    from analytical_astro_prop.ephemerides import JPLEphemeris
    from analytical_astro_prop.frames import EarthOrientation
    from analytical_astro_prop.propagation import Model, NodeMatrices

# ------------------------------------------------------------------ the Earth's shape


class Ellipsoid:
    """An oblate ellipsoid of equatorial radius ``a`` (km) and flattening ``f``."""

    def __init__(self, a: float, f: float) -> None:
        self.a, self.f = a, f
        self.e2 = f * (2.0 - f)
        self.g = 1.0 - f

    @overload
    def geodetic(self, x: float, y: float, z: float, iterations: int = 4) -> tuple[float, float, float]: ...
    @overload
    def geodetic(self, x: Node, y: Node, z: Node, iterations: int = 4) -> tuple[Node, Node, Node]: ...
    @overload
    def geodetic(self, x: Value, y: Value, z: Value, iterations: int = 4) -> tuple[Value, Value, Value]: ...
    def geodetic(self, x: Value, y: Value, z: Value, iterations: int = 4) -> tuple[Value, Value, Value]:
        """``(latitude, longitude, height)`` (rad, rad, km) of the body-fixed point,
        by Fukushima's Halley iteration (as Orekit, here a fixed number of steps;
        from orbital heights four reach round-off). Numbers or graph nodes.

        Parameters
        ----------
        x : Value
            Body-fixed x, km.
        y : Value
            Body-fixed y, km.
        z : Value
            Body-fixed z, km.
        iterations : int, default 4
            Number of Halley steps.

        Returns
        -------
        tuple[Value, Value, Value]
            Latitude, longitude and height.
        """
        r2 = x * x + y * y
        r = hvc.sqrt(r2)
        lon = hvc.atan2(y, x)
        c = self.a * self.e2
        zc = self.g * z
        sn, cn = z, self.g * r
        for _ in range(iterations):
            an2 = cn * cn + sn * sn
            an = hvc.sqrt(an2)
            # scale invariant: normalize to an = 1 each step
            sn, cn = sn / an, cn / an
            csncn = c * sn * cn
            bn = 1.5 * csncn * ((r * sn - zc * cn) - csncn)
            sn, cn = (zc + c * sn * sn * sn) - bn * sn, (r - c * cn * cn * cn) - bn * cn
        an = hvc.sqrt(cn * cn + sn * sn)
        cc = self.g * cn
        h = (r * cc + z * sn - self.a * self.g * an) / hvc.sqrt(an * an - self.e2 * cn * cn)
        lat = hvc.atan2(sn, cc)
        return lat, lon, h


WGS84 = Ellipsoid(6378.137, 1.0 / 298.257223563)


# ------------------------------------------------------------------ the frame


def _nodes(g: hvc.Graph, ids: Iterable[int]) -> list[Node]:
    return [Node(g, i) for i in ids]


def earth_fixed(model: "Model") -> "NodeMatrices":
    """``(M, Mdot)``: the GCRF-to-ITRF rotation on the graph and its exact time
    derivative, as nested lists of nodes (shared by the forces of a model).

    Parameters
    ----------
    model : Model
        The propagator's model, to record on.

    Returns
    -------
    NodeMatrices
        The rotation and its rate.
    """
    if model.earth_fixed is None:
        from analytical_astro_prop.frames import EarthOrientation
        g = model.graph
        rotation = EarthOrientation().on_graph(model)
        rate = [[g.gradient(m, ["t"])[0] for m in row] for row in rotation]
        model.earth_fixed = ([_nodes(g, row) for row in rotation], [_nodes(g, row) for row in rate])
    return model.earth_fixed


def _mv(m: Sequence[Sequence[Value]], v: Sequence[Value]) -> list[Value]:
    return [m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] for i in range(3)]


def _mtv(m: Sequence[Sequence[Value]], v: Sequence[Value]) -> list[Value]:
    return [m[0][i] * v[0] + m[1][i] * v[1] + m[2][i] * v[2] for i in range(3)]


def rotation_rate(orientation: "EarthOrientation", epoch: Epoch, h: float = 8.0) -> FloatArray:
    """``dM/dt`` of the GCRF-to-ITRF rotation, NumPy, by a fourth-order central
    difference (truncation ~1e-15, for checks).

    Parameters
    ----------
    orientation : EarthOrientation
        The Earth's orientation.
    epoch : Epoch
        The instant.
    h : float, default 8.0
        Step of the difference, s.

    Returns
    -------
    FloatArray
        The rate, 1/s.
    """
    m = orientation.gcrf_to_itrf
    return (8 * (m(epoch + h) - m(epoch + -h)) - (m(epoch + 2 * h) - m(epoch + -2 * h))) / (12 * h)


def air_velocity(r: npt.ArrayLike, epoch: Epoch, orientation: "EarthOrientation | None" = None) -> FloatArray:
    """The velocity (km/s, GCRF) of the air at ``r`` turning with the Earth, NumPy.

    Parameters
    ----------
    r : npt.ArrayLike
        Position, km, GCRF.
    epoch : Epoch
        The instant.
    orientation : EarthOrientation | None, default None
        The Earth's orientation; by default from the data directory.

    Returns
    -------
    FloatArray
        The velocity.
    """
    from analytical_astro_prop.frames import EarthOrientation
    eo = orientation or EarthOrientation()
    return rotation_rate(eo, epoch).T @ (eo.gcrf_to_itrf(epoch) @ np.asarray(r, float))


# ------------------------------------------------------------------ density models


class SimpleExponential:
    """``rho0 exp((h0 - h) / H)``: ``rho0`` kg/m^3 at geodetic height ``h0`` (km),
    scale height ``H`` (km)."""

    def __init__(self, rho0: float, h0: float, scale_height: float, ellipsoid: Ellipsoid = WGS84) -> None:
        self.rho0, self.h0, self.scale_height, self.ellipsoid = rho0, h0, scale_height, ellipsoid

    def density(self, r_itrf: Sequence[Value], sun_itrf: Sequence[Value] | None = None) -> Value:
        """Density that falls exponentially with geodetic height.

        Parameters
        ----------
        r_itrf : Sequence[Value]
            Position, km, Earth-fixed.
        sun_itrf : Sequence[Value] | None, default None
            The Sun's position, which this model does not use.

        Returns
        -------
        Value
            Density, kg/m^3.
        """
        _, _, h = self.ellipsoid.geodetic(r_itrf[0], r_itrf[1], r_itrf[2])
        return self.rho0 * hvc.exp((self.h0 - h) / self.scale_height)

    needs_sun = False


# Montenbruck & Gill table 3.8 (as Orekit): height (km), minimum and maximum
# density (kg/m^3) for mean solar activity.
HARRIS_PRIESTER = (
    (100.0, 4.974e-07, 4.974e-07), (120.0, 2.490e-08, 2.490e-08), (130.0, 8.377e-09, 8.710e-09),
    (140.0, 3.899e-09, 4.059e-09), (150.0, 2.122e-09, 2.215e-09), (160.0, 1.263e-09, 1.344e-09),
    (170.0, 8.008e-10, 8.758e-10), (180.0, 5.283e-10, 6.010e-10), (190.0, 3.617e-10, 4.297e-10),
    (200.0, 2.557e-10, 3.162e-10), (210.0, 1.839e-10, 2.396e-10), (220.0, 1.341e-10, 1.853e-10),
    (230.0, 9.949e-11, 1.455e-10), (240.0, 7.488e-11, 1.157e-10), (250.0, 5.709e-11, 9.308e-11),
    (260.0, 4.403e-11, 7.555e-11), (270.0, 3.430e-11, 6.182e-11), (280.0, 2.697e-11, 5.095e-11),
    (290.0, 2.139e-11, 4.226e-11), (300.0, 1.708e-11, 3.526e-11), (320.0, 1.099e-11, 2.511e-11),
    (340.0, 7.214e-12, 1.819e-11), (360.0, 4.824e-12, 1.337e-11), (380.0, 3.274e-12, 9.955e-12),
    (400.0, 2.249e-12, 7.492e-12), (420.0, 1.558e-12, 5.684e-12), (440.0, 1.091e-12, 4.355e-12),
    (460.0, 7.701e-13, 3.362e-12), (480.0, 5.474e-13, 2.612e-12), (500.0, 3.916e-13, 2.042e-12),
    (520.0, 2.819e-13, 1.605e-12), (540.0, 2.042e-13, 1.267e-12), (560.0, 1.488e-13, 1.005e-12),
    (580.0, 1.092e-13, 7.997e-13), (600.0, 8.070e-14, 6.390e-13), (620.0, 6.012e-14, 5.123e-13),
    (640.0, 4.519e-14, 4.121e-13), (660.0, 3.430e-14, 3.325e-13), (680.0, 2.632e-14, 2.691e-13),
    (700.0, 2.043e-14, 2.185e-13), (720.0, 1.607e-14, 1.779e-13), (740.0, 1.281e-14, 1.452e-13),
    (760.0, 1.036e-14, 1.190e-13), (780.0, 8.496e-15, 9.776e-14), (800.0, 7.069e-15, 8.059e-14),
    (840.0, 4.680e-15, 5.741e-14), (880.0, 3.200e-15, 4.210e-14), (920.0, 2.210e-15, 3.130e-14),
    (960.0, 1.560e-15, 2.360e-14), (1000.0, 1.150e-15, 1.810e-14))


def _piecewise(h: Value, nodes: Sequence[float], values: Sequence[float]) -> Value:
    """The interpolant of ``values`` at ``nodes`` in ``h``, linear between nodes
    (extended from the end intervals), as selects."""
    k = [(values[i + 1] - values[i]) / (nodes[i + 1] - nodes[i]) for i in range(len(nodes) - 1)]
    out = values[0] + k[0] * (h - nodes[0])
    for i in range(1, len(nodes) - 1):
        out = hvc.where(h - nodes[i], values[i] + k[i] * (h - nodes[i]), out)
    return out


class HarrisPriester:
    """The modified Harris-Priester density: between the table's minimum and maximum
    by ``cos^n(psi / 2)``, ``psi`` the angle from the diurnal bulge (the Sun's
    direction turned 30 degrees east about the pole). Heights are Orekit's
    (``r`` less the ellipsoid's geocentric radius), from 100 to 1000 km; zero above."""

    needs_sun = True
    LAG = math.radians(30.0)

    def __init__(self, n: int = 4, table: Sequence[tuple[float, float, float]] = HARRIS_PRIESTER,
                 ellipsoid: Ellipsoid = WGS84) -> None:
        self.n, self.table, self.ellipsoid = n, table, ellipsoid
        h = [row[0] for row in table]
        self._h = h
        self._log_min = [math.log(row[1]) for row in table]
        self._log_max = [math.log(row[2]) for row in table]

    def height(self, r: Sequence[Value]) -> tuple[Value, Value]:
        """Height above the ellipsoid along the radius, as the model defines it.

        Parameters
        ----------
        r : Sequence[Value]
            Position, km, Earth-fixed.

        Returns
        -------
        tuple[Value, Value]
            The height and the distance from the Earth's centre, km.
        """
        e = self.ellipsoid
        n = hvc.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
        sl = r[2] / n
        return n - e.a * hvc.sqrt((1.0 - e.e2) / (1.0 - e.e2 * (1.0 - sl * sl))), n

    def kinks(self, r_itrf: Sequence[Value]) -> Value:
        """A guard that crosses zero at each of the table's heights, where the
        density's slope jumps: ``sin(pi p(h))`` with ``p`` the table index,
        interpolated.

        Parameters
        ----------
        r_itrf : Sequence[Value]
            Position, km, Earth-fixed.

        Returns
        -------
        Value
            The guard's value.
        """
        h, _ = self.height(r_itrf)
        return hvc.sin(math.pi * _piecewise(h, self._h, [float(i) for i in range(len(self._h))]))

    def density(self, r_itrf: Sequence[Value], sun_itrf: Sequence[Value] | None = None) -> Value:
        """Density between the table's night and day profiles, by the angle from the diurnal bulge.

        Parameters
        ----------
        r_itrf : Sequence[Value]
            Position, km, Earth-fixed.
        sun_itrf : Sequence[Value] | None, default None
            The Sun's position in the same frame.

        Returns
        -------
        Value
            Density, kg/m^3.

        Raises
        ------
        ValueError
            If the Sun's position is not given.
        """
        h, rn = self.height(r_itrf)
        cl, sl = math.cos(self.LAG), math.sin(self.LAG)
        s = sun_itrf
        if s is None:
            raise ValueError("Harris-Priester needs the Sun's position")
        b = [s[0] * cl - s[1] * sl, s[0] * sl + s[1] * cl, s[2]]
        bn = hvc.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
        cos_psi = (b[0] * r_itrf[0] + b[1] * r_itrf[1] + b[2] * r_itrf[2]) / (bn * rn)
        c2 = (1.0 + cos_psi) / 2.0
        cos_pow = c2 * c2 ** ((self.n - 2) / 2.0) if self.n != 4 else c2 * c2
        rho_min = hvc.exp(_piecewise(h, self._h, self._log_min))
        rho_max = hvc.exp(_piecewise(h, self._h, self._log_max))
        rho = rho_min + (rho_max - rho_min) * cos_pow
        return hvc.where(h - self._h[-1], 0.0 * rho, rho)


# ------------------------------------------------------------------ spacecraft and force


class DensityModel(Protocol):
    """An atmosphere given as a density of the Earth-fixed position (and the Sun's, if
    ``needs_sun``), on numbers or graph nodes."""

    needs_sun: bool

    def density(self, r_itrf: Sequence[Value], sun_itrf: Sequence[Value] | None = None) -> Value:
        """Density at an Earth-fixed position.

        Parameters
        ----------
        r_itrf : Sequence[Value]
            Position, km, Earth-fixed.
        sun_itrf : Sequence[Value] | None, default None
            The Sun's position in the same frame, for models that need it.

        Returns
        -------
        Value
            Density, kg/m^3.
        """
        ...


@runtime_checkable
class Kinked(Protocol):
    """A density model whose density kinks where ``kinks`` crosses zero."""

    def kinks(self, r_itrf: Sequence[Value]) -> Value:
        """A guard that crosses zero wherever the density is not smooth.

        Parameters
        ----------
        r_itrf : Sequence[Value]
            Position, km, Earth-fixed.

        Returns
        -------
        Value
            The guard's value.
        """
        ...


@runtime_checkable
class GraphDensity(Protocol):
    """An atmosphere that records its own density on a graph and evaluates it on numbers
    (such as :class:`~analytical_astro_prop.nrlmsise00.NRLMSISE00`)."""

    def on_graph(self, model: "Model", r: Sequence[Node], rb: Sequence[Node]) -> Value:
        """Density recorded on a model's graph, with whatever segment data it needs.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.
        r : Sequence[Node]
            Position, km, GCRF.
        rb : Sequence[Node]
            The same position, Earth-fixed.

        Returns
        -------
        Value
            Density, kg/m^3.
        """
        ...

    def density_at(self, r: npt.ArrayLike, epoch: Epoch, rotation: FloatArray) -> float:
        """Density at one position and instant, in NumPy.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km, GCRF.
        epoch : Epoch
            The instant.
        rotation : FloatArray
            The GCRF-to-ITRF rotation then.

        Returns
        -------
        float
            Density, kg/m^3.
        """
        ...


#: The atmospheres :class:`Drag` takes.
Atmosphere: TypeAlias = DensityModel | GraphDensity


class DragSpacecraft(Protocol):
    """A spacecraft's drag: ``Cd A / m`` (m^2/kg)."""

    @property
    def ballistic(self) -> float:
        """Drag coefficient times area over mass, m^2/kg."""
        ...


def _float(v: Value) -> float:
    if isinstance(v, Node):
        raise TypeError("a density on numbers came out as a graph node")
    return v


def _nodes_of(g: hvc.Graph, values: Iterable[Value]) -> list[Node]:
    """Values as nodes of ``g`` (numbers as constants)."""
    return [v if isinstance(v, Node) else Node(g, g.const(float(v))) for v in values]


class IsotropicDrag:
    """A spacecraft whose drag is the same from any direction: ``area`` (m^2), drag
    coefficient ``cd``, ``mass`` (kg)."""

    def __init__(self, area: float, cd: float, mass: float) -> None:
        self.area, self.cd, self.mass = area, cd, mass

    @property
    def ballistic(self) -> float:
        """``Cd A / m`` (m^2/kg)."""
        return self.cd * self.area / self.mass


class Drag:
    """Atmospheric drag on ``spacecraft`` in ``atmosphere`` (a density model), the
    air turning with the Earth. A force model (needs the propagator's epoch)."""

    def __init__(self, atmosphere: Atmosphere, spacecraft: DragSpacecraft,
                 ephemeris: "JPLEphemeris | None" = None) -> None:
        self.atmosphere, self.spacecraft = atmosphere, spacecraft
        self.ephemeris = ephemeris

    def _sun(self) -> "JPLEphemeris":
        if self.ephemeris is None:
            from analytical_astro_prop.ephemerides import de440
            self.ephemeris = de440()
        return self.ephemeris

    def _accel(self, rho: Value, v_rel: Sequence[Value]) -> list[Value]:
        # 1/2 rho Cd A / m (1/m) |v| v (km^2/s^2): km/s^2 with 1000 m/km
        k = 500.0 * self.spacecraft.ballistic * rho * hvc.sqrt(
            v_rel[0] * v_rel[0] + v_rel[1] * v_rel[1] + v_rel[2] * v_rel[2])
        return [k * c for c in v_rel]

    def on_graph(self, model: "Model") -> list[int]:
        """Record the drag acceleration: the force model's interface to a propagator.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.

        Returns
        -------
        list[int]
            The acceleration's three components, as steps.
        """
        g = model.graph
        rotation, rate = earth_fixed(model)
        r, v = _nodes(g, model.r), _nodes(g, model.v)
        rb = _mv(rotation, r)
        v_air = _mtv(rate, rb)
        if isinstance(self.atmosphere, GraphDensity):
            rho = self.atmosphere.on_graph(model, r, _nodes_of(g, rb))
        else:
            sun = None
            if self.atmosphere.needs_sun:
                sun = _mv(rotation, _nodes(g, self._sun().on_graph(model, "sun")))
            rho = self.atmosphere.density(rb, sun)
            if isinstance(self.atmosphere, Kinked):
                model.add_event(_nodes_of(g, [self.atmosphere.kinks(rb)])[0].id)
        a = self._accel(rho, [va - vi for va, vi in zip(v_air, v, strict=True)])
        return [ai.id if isinstance(ai, Node) else g.const(float(ai)) for ai in a]

    def density(self, r: npt.ArrayLike, epoch: Epoch, orientation: "EarthOrientation | None" = None) -> float:
        """The density (kg/m^3) at ``r`` (GCRF), NumPy.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km, GCRF.
        epoch : Epoch
            The instant.
        orientation : EarthOrientation | None, default None
            The Earth's orientation; by default from the data directory.

        Returns
        -------
        float
            Density, kg/m^3.
        """
        from analytical_astro_prop.frames import EarthOrientation
        rotation = (orientation or EarthOrientation()).gcrf_to_itrf(epoch)
        if isinstance(self.atmosphere, GraphDensity):
            return self.atmosphere.density_at(r, epoch, rotation)
        sun = rotation @ self._sun().geocentric("sun", epoch) if self.atmosphere.needs_sun else None
        rb = [float(c) for c in rotation @ np.asarray(r, float)]
        return _float(self.atmosphere.density(rb, None if sun is None else [float(c) for c in sun]))

    def acceleration(self, r: npt.ArrayLike, v: npt.ArrayLike, epoch: Epoch,
                     orientation: "EarthOrientation | None" = None, v_air: npt.ArrayLike | None = None) -> FloatArray:
        """NumPy, for checks: the air's velocity by :func:`air_velocity`, unless given.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km, GCRF.
        v : npt.ArrayLike
            Velocity, km/s, GCRF.
        epoch : Epoch
            The instant.
        orientation : EarthOrientation | None, default None
            The Earth's orientation; by default from the data directory.
        v_air : npt.ArrayLike | None, default None
            The air's velocity, km/s, GCRF.

        Returns
        -------
        FloatArray
            Acceleration, km/s^2.
        """
        if v_air is None:
            v_air = air_velocity(r, epoch, orientation)
        rho = self.density(r, epoch, orientation)
        v_rel = [float(c) for c in np.asarray(v_air, float) - np.asarray(v, float)]
        return np.array([_float(a) for a in self._accel(rho, v_rel)])
