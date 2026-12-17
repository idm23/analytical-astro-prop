"""Reference frames: GCRF, EME2000 and ITRF (IERS Conventions 2010).

The terrestrial frame is reached from the celestial one by the CIO-based
transformation of the IERS Conventions (2010), chapter 5:

    [GCRS] = Q(t) R(t) W(t) [ITRS]

- ``Q``: precession-nutation, from the coordinates ``X, Y`` of the celestial
  intermediate pole (IAU 2006/2000A series, tables 5.2a and 5.2b, plus the
  observed offsets ``dX, dY``) and the CIO locator ``s`` (table 5.2d, which gives
  ``s + XY/2``);
- ``R = rot3(-ERA)``: Earth's rotation, by the Earth rotation angle of UT1;
- ``W = rot3(-s') rot2(xp) rot1(yp)``: polar motion, with the TIO locator
  ``s' = -47 uas t``.

The series' arguments are the IERS 2010 fundamental arguments of TT (in Julian
centuries since J2000). EME2000 differs from GCRF by the frame bias.

Matrices here map coordinates: ``r_itrf = gcrf_to_itrf(epoch) @ r_gcrf``.
"""

import functools
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt

from analytical_astro_prop import data, eop
from analytical_astro_prop.eop import EOPTable
from analytical_astro_prop.timescales import DAY, Epoch
from analytical_astro_prop.types import FloatArray

if TYPE_CHECKING:
    from analytical_astro_prop.propagation import Model

ARCSEC = math.pi / (180 * 3600)
UAS = ARCSEC * 1e-6
TWO_PI = 2 * math.pi

# The Earth rotation angle, ERA = 2 pi (ERA0 + (1 + ERA1_FRACTION) Du), Du = JD(UT1) - 2451545.0.
ERA0 = 0.7790572732640
ERA1_FRACTION = 0.00273781191135448       # ERA1 - 1, written out: 1.0027... - 1 loses digits
ERA_RATE = TWO_PI * (1.0 + ERA1_FRACTION) / DAY            # rad/s of UT1


def rot1(a: float) -> FloatArray:
    """The matrix that turns the coordinate axes by an angle about x.

    Parameters
    ----------
    a : float
        Angle, rad.

    Returns
    -------
    FloatArray
        The 3 x 3 matrix.
    """
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def rot2(a: float) -> FloatArray:
    """The matrix that turns the coordinate axes by an angle about y.

    Parameters
    ----------
    a : float
        Angle, rad.

    Returns
    -------
    FloatArray
        The 3 x 3 matrix.
    """
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def rot3(a: float) -> FloatArray:
    """The matrix that turns the coordinate axes by an angle about z.

    Parameters
    ----------
    a : float
        Angle, rad.

    Returns
    -------
    FloatArray
        The 3 x 3 matrix.
    """
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


# ------------------------------------------------------------------ fundamental arguments

# Delaunay arguments l, l', F, D, Omega (IERS 2010, eq. 5.43): degrees, then arcsec * t^k.
_DELAUNAY = [
    (134.96340251, [1717915923.2178, 31.8792, 0.051635, -0.00024470]),
    (357.52910918, [129596581.0481, -0.5532, 0.000136, -0.00001149]),
    (93.27209062, [1739527262.8478, -12.7512, -0.001037, 0.00000417]),
    (297.85019547, [1602961601.2090, -6.3706, 0.006593, -0.00003169]),
    (125.04455501, [-6962890.5431, 7.4722, 0.007702, -0.00005939]),
]
# Planetary mean longitudes L_Me .. L_Ne and the general precession p_A (eq. 5.44), rad.
_PLANETARY = [
    (4.402608842, 2608.7903141574), (3.176146697, 1021.3285546211),
    (1.753470314, 628.3075849991), (6.203480913, 334.0612426700),
    (0.599546497, 52.9690962641), (0.874016757, 21.3299104960),
    (5.481293872, 7.4781598567), (5.311886287, 3.8133035638),
]


def fundamental_arguments(t: npt.ArrayLike) -> FloatArray:
    """The 14 arguments (rad) at ``t`` TT Julian centuries (a number or an array).

    Parameters
    ----------
    t : npt.ArrayLike
        TT Julian centuries since J2000.0.

    Returns
    -------
    FloatArray
        The arguments, along the first axis.
    """
    t = np.asarray(t, dtype=float)
    out = []
    for deg, c in _DELAUNAY:
        arcsec = c[0] * t + c[1] * t ** 2 + c[2] * t ** 3 + c[3] * t ** 4
        out.append(np.radians(deg) + np.mod(arcsec, 1296000.0) * ARCSEC)
    for a, b in _PLANETARY:
        out.append(a + b * t)
    out.append(0.02438175 * t + 0.00000538691 * t ** 2)
    return np.stack(out)


# ------------------------------------------------------------------ the CIP series

class Series:
    """An IERS series: ``polynomial(t) + sum_j t^j sum_i (a_s sin ARG_i + a_c cos ARG_i)``
    in microarcseconds, ``ARG_i`` an integer combination of the fundamental arguments."""

    def __init__(self, text: str) -> None:
        lines = text.splitlines()
        k = next(i for i, ln in enumerate(lines) if ln.strip().startswith("Polynomial part"))
        poly_line = next(ln for ln in lines[k + 1:] if ln.strip())
        self.poly = _polynomial(poly_line)
        j = None
        rows = []
        for ln in lines:
            m = re.match(r"\s*j\s*=\s*(\d+)", ln)
            if m:
                j = int(m.group(1))
                continue
            parts = ln.split()
            if j is None or len(parts) != 17:
                continue
            rows.append((j, float(parts[1]), float(parts[2]), *(int(p) for p in parts[3:])))
        a = np.array(rows)
        self.power = a[:, 0].astype(int)
        self.sin = a[:, 1]
        self.cos = a[:, 2]
        self.mult = a[:, 3:].astype(float)

    @overload
    def __call__(self, t: float) -> float: ...
    @overload
    def __call__(self, t: npt.ArrayLike) -> FloatArray | float: ...
    def __call__(self, t: npt.ArrayLike) -> FloatArray | float:
        """The value (rad) at ``t`` TT Julian centuries (number or 1-d array)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        args = self.mult @ fundamental_arguments(t)            # (terms, len(t))
        terms = self.sin[:, None] * np.sin(args) + self.cos[:, None] * np.cos(args)
        terms *= t[None, :] ** self.power[:, None]
        poly = sum(c * t ** n for n, c in enumerate(self.poly))
        out = (poly + terms.sum(axis=0)) * UAS
        return out if out.size > 1 else float(out[0])


def _polynomial(line: str) -> list[float]:
    """The coefficients of a line like ``- 16617. + 2004191898. t - 429782.9 t^2``."""
    coeffs: dict[int, float] = {}
    for sign, num, power in re.findall(r"([+-]?)\s*([\d.]+)\s*(t(?:\^\d)?)?", line):
        n = 0 if not power else (1 if power == "t" else int(power[2:]))
        coeffs[n] = float(num) * (-1 if sign == "-" else 1)
    return [coeffs.get(n, 0.0) for n in range(max(coeffs) + 1)]


@functools.cache
def cip_series() -> tuple[Series, Series, Series]:
    """``(X, Y, s + XY/2)`` as :class:`Series` (tables 5.2a, 5.2b, 5.2d).

    Returns
    -------
    tuple[Series, Series, Series]
        The three series, read once per process.
    """
    x, y, s = (Series(data.iers_table(n)) for n in ("tab5.2a", "tab5.2b", "tab5.2d"))
    return x, y, s


def cip(t: float) -> tuple[float, float, float]:
    """``(X, Y, s)`` (rad) of the IAU 2006/2000A model at ``t`` TT centuries, without the
    observed offsets.

    Parameters
    ----------
    t : float
        TT Julian centuries since J2000.0.

    Returns
    -------
    tuple[float, float, float]
        The pole's coordinates and the CIO locator.
    """
    x_series, y_series, s_series = cip_series()
    x, y = x_series(t), y_series(t)
    return x, y, s_series(t) - x * y / 2


# ------------------------------------------------------------------ matrices

def q_matrix(x: float, y: float, s: float) -> FloatArray:
    """``Q`` (CIRS -> GCRS coordinates) from the CIP's ``X, Y`` and the CIO locator ``s``
    (IERS 2010 eq. 5.10).

    Parameters
    ----------
    x : float
        The CIP's ``X``, rad.
    y : float
        The CIP's ``Y``, rad.
    s : float
        The CIO locator, rad.

    Returns
    -------
    FloatArray
        The 3 x 3 matrix.
    """
    z = math.sqrt(max(0.0, 1.0 - x * x - y * y))
    a = 1.0 / (1.0 + z)
    p_mat = np.array([[1 - a * x * x, -a * x * y, x],
                  [-a * x * y, 1 - a * y * y, y],
                  [-x, -y, 1 - a * (x * x + y * y)]])
    return p_mat @ rot3(s)


def era(mjd_ut1: float | tuple[float, float]) -> float:
    """The Earth rotation angle (rad, in [0, 2 pi)) at the UT1 modified Julian date,
    given as a pair ``(day, fraction)`` or a float.

    Parameters
    ----------
    mjd_ut1 : float | tuple[float, float]
        The date. A pair keeps the fraction's precision.

    Returns
    -------
    float
        The angle.
    """
    if isinstance(mjd_ut1, tuple):
        day, frac = mjd_ut1
    else:
        day = math.floor(mjd_ut1)
        frac = mjd_ut1 - day
    du_whole = day - 51544.5          # Du = JD - 2451545.0 = MJD - 51544.5
    f = (ERA0 + ERA1_FRACTION * (du_whole + frac) + frac + 0.5) % 1.0
    return TWO_PI * f


def bias() -> FloatArray:
    """EME2000 <- GCRF coordinates (the frame bias, IERS 2003/2010):
    ``rot1(-eta0) rot2(xi0) rot3(dalpha0)``.

    Returns
    -------
    FloatArray
        The 3 x 3 matrix.
    """
    eps0 = 84381.448 * ARCSEC
    dpsi, deps, dalpha = -0.041775 * ARCSEC, -0.0068192 * ARCSEC, -0.0146 * ARCSEC
    return rot1(-deps) @ rot2(dpsi * math.sin(eps0)) @ rot3(dalpha)


@dataclass(frozen=True)
class OrientationParameters:
    """The angles of the GCRF-to-ITRF rotation at one date, all rad: the CIP's ``X, Y``
    (with the observed offsets) and ``s``, the Earth rotation angle ``era``, the pole
    ``xp, yp`` and the TIO locator ``sp`` (s')."""

    X: float
    Y: float
    s: float
    era: float
    xp: float
    yp: float
    sp: float


class EarthOrientation:
    """The terrestrial frame's orientation from an :class:`~analytical_astro_prop.eop.EOPTable`
    (default: the data directory's)."""

    def __init__(self, table: EOPTable | None = None) -> None:
        self.table = table if table is not None else eop.iers2010()

    def parameters(self, epoch: Epoch) -> OrientationParameters:
        """The angles of the rotation from the GCRF to the ITRF at ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        OrientationParameters
            The angles.
        """
        t = epoch.tt_centuries()
        x_series, y_series, s_series = cip_series()
        e = self.table.at(epoch.mjd_utc())
        x, y = x_series(t) + e.dx, y_series(t) + e.dy
        s = s_series(t) - x * y / 2
        ut1 = Epoch.tai(epoch.day, epoch.sec + e.ut1_tai)
        return OrientationParameters(X=x, Y=y, s=s, era=era((ut1.day, ut1.sec / DAY)), xp=e.xp, yp=e.yp,
                                     sp=-47e-6 * ARCSEC * t)

    def gcrf_to_itrf(self, epoch: Epoch) -> FloatArray:
        """``M`` with ``r_itrf = M @ r_gcrf`` at ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        FloatArray
            The 3 x 3 rotation.
        """
        p = self.parameters(epoch)
        q_mat = q_matrix(p.X, p.Y, p.s)
        r_mat = rot3(-p.era)
        w_mat = rot3(-p.sp) @ rot2(p.xp) @ rot1(p.yp)
        return (q_mat @ r_mat @ w_mat).T


    def on_graph(self, model: "Model", degree: int = 8) -> list[list[int]]:
        """``M(t)`` with ``r_itrf = M r_gcrf``, as 3 x 3 step ids on ``model``'s graph
        (shared by the forces that use it).

        Over each UTC day of the propagation, the CIP's ``X, Y`` (with ``dX, dY``),
        ``s + XY/2``, the pole and ``UT1 - TAI`` are Chebyshev series of ``degree`` in
        time, fitted at the start of each segment. The Earth Orientation parameters
        are cubics within a day, so they are exact; ``X, Y, s`` are fitted far below a
        microarcsecond. The Earth rotation angle is its value at the start of the
        segment plus its rate times the UT1 time elapsed, so it stays exact over the
        day.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.
        degree : int, default 8
            Degree of the Chebyshev series.

        Returns
        -------
        list[list[int]]
            The rotation's rows.
        """
        if degree in model.orientation:
            table, rotation = model.orientation[degree]
            if table is not self.table:
                raise ValueError("forces of one propagator must share an Earth orientation table")
            return rotation
        g = model.graph
        epoch = model.require_epoch("the Earth's orientation")

        def slow(ts: npt.ArrayLike) -> FloatArray:
            """X, Y, S (= s + XY/2), xp, yp, UT1 - TAI at seconds ``ts`` from the epoch."""
            ts = np.atleast_1d(ts)
            x_series, y_series, s_series = cip_series()
            out = np.zeros((6, len(ts)))
            for k, t in enumerate(ts):
                e = epoch + float(t)
                tc = e.tt_centuries()
                q = self.table.at(e.mjd_utc())
                out[:, k] = [x_series(tc) + q.dx, y_series(tc) + q.dy, s_series(tc), q.xp, q.yp, q.ut1_tai]
            return out

        x, y, s_xy, xp, yp, ut1_tai = model.series("_eop", slow, degree)
        era_a, dut_a, ta = model.segment_data(
            "_era", 3, lambda a, b: [*self._era_start(epoch + a), a])
        # ERA(t) = ERA(t_a) + rate ((t - t_a) + (UT1-TAI)(t) - (UT1-TAI)(t_a))
        era_t = g.add(era_a, g.mul(g.const(ERA_RATE),
                                   g.add(g.sub(model.t, ta), g.sub(ut1_tai, dut_a))))
        # s = S - XY/2;  Q = P(X, Y) rot3(s)
        s = g.sub(s_xy, g.mul(g.const(0.5), g.mul(x, y)))
        rotation = _gcrf_to_itrf_steps(g, x, y, s, era_t, xp, yp, self._sprime_steps(model))
        model.orientation[degree] = (self.table, rotation)
        return rotation

    def _era_start(self, e: Epoch) -> list[float]:
        """``[ERA, UT1 - TAI]`` at the epoch ``e``."""
        ut1_tai = self.table.at(e.mjd_utc()).ut1_tai
        ut1 = Epoch.tai(e.day, e.sec + ut1_tai)
        return [era((ut1.day, ut1.sec / DAY)), ut1_tai]

    def _sprime_steps(self, model: "Model") -> int:
        """``s' = -47 uas t`` (TT centuries), constant over a segment to 1e-21 rad."""
        epoch = model.require_epoch("the Earth's orientation")
        (sp_,) = model.segment_data("_sprime", 1, lambda a, b: [
            -47e-6 * ARCSEC * (epoch + (a + b) / 2).tt_centuries()])
        return sp_


def _rot_steps(g: hvc.Graph, axis: int, c: int, s: int) -> list[list[int]]:
    """The IERS rotation ``R_axis`` (passive) with cosine and sine steps ``c, s``."""
    z, o = g.zero, g.one
    ns = g.neg(s)
    if axis == 1:
        return [[o, z, z], [z, c, s], [z, ns, c]]
    if axis == 2:
        return [[c, z, ns], [z, o, z], [s, z, c]]
    return [[c, s, z], [ns, c, z], [z, z, o]]


def _matmul_steps(g: hvc.Graph, a_mat: Sequence[Sequence[int]], b_mat: Sequence[Sequence[int]]) -> list[list[int]]:
    return [[_dot(g, [a_mat[i][k] for k in range(3)], [b_mat[k][j] for k in range(3)]) for j in range(3)]
            for i in range(3)]


def _dot(g: hvc.Graph, a: Iterable[int], b: Iterable[int]) -> int:
    out = None
    for ai, bi in zip(a, b, strict=True):
        if ai == g.zero or bi == g.zero:
            continue
        term = bi if ai == g.one else (ai if bi == g.one else g.mul(ai, bi))
        out = term if out is None else g.add(out, term)
    return g.zero if out is None else out


def _transpose(a_mat: Sequence[Sequence[int]]) -> list[list[int]]:
    return [[a_mat[j][i] for j in range(3)] for i in range(3)]


def _gcrf_to_itrf_steps(g: hvc.Graph, x: int, y: int, s: int, era_t: int, xp: int, yp: int,
                        sprime: int) -> list[list[int]]:
    """``(Q R W)^T`` as steps, from the CIP ``x, y``, the CIO locator ``s``, the ERA, the
    pole ``xp, yp`` and the TIO locator ``s'``."""
    r2 = g.add(g.mul(x, x), g.mul(y, y))
    zc = g.sqrt(g.sub(g.one, r2))
    a = g.div(g.one, g.add(g.one, zc))
    axy = g.neg(g.mul(a, g.mul(x, y)))
    p_mat = [[g.sub(g.one, g.mul(a, g.mul(x, x))), axy, x],
         [axy, g.sub(g.one, g.mul(a, g.mul(y, y))), y],
         [g.neg(x), g.neg(y), g.sub(g.one, g.mul(a, r2))]]
    def trig(v: int) -> tuple[int, int]:
        return g.unary("cos", v), g.unary("sin", v)
    q_mat = _matmul_steps(g, p_mat, _rot_steps(g, 3, *trig(s)))
    r_mat = _rot_steps(g, 3, *trig(g.neg(era_t)))
    w_mat = _matmul_steps(g, _matmul_steps(g, _rot_steps(g, 3, *trig(g.neg(sprime))),
                                       _rot_steps(g, 2, *trig(xp))), _rot_steps(g, 1, *trig(yp)))
    return _transpose(_matmul_steps(g, _matmul_steps(g, q_mat, r_mat), w_mat))


def gcrf_to_itrf(epoch: Epoch) -> FloatArray:
    """``M`` with ``r_itrf = M @ r_gcrf`` at ``epoch``, from the data directory's EOP.

    Parameters
    ----------
    epoch : Epoch
        The instant.

    Returns
    -------
    FloatArray
        The 3 x 3 rotation.
    """
    return _default().gcrf_to_itrf(epoch)


@functools.cache
def _default() -> EarthOrientation:
    return EarthOrientation()
