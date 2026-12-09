"""The NRLMSISE-00 atmosphere (Picone, Hedin, Drob and Aikin, 2002), as Orekit has it.

:func:`model` is the model itself, ported from Orekit's ``NRLMSISE00`` (13.1.9), which
follows the NRL code: the densities of He, O, N2, O2, Ar, H, N and anomalous O and the
total mass density at a geodetic latitude, longitude and height, a day of the year,
a time of day, a local solar time, the solar flux F10.7 (the previous day's and its
81-day average) and the geomagnetic index Ap. It keeps the original's approximate
constants (``DEG_TO_RAD = 1.74533e-2`` ...) and its order of evaluation, so it
reproduces Orekit to round-off.

The model is written with ``hybrid_variational_compiler``'s functions, so the same
code runs on numbers (one branch taken, as in Orekit) and on graph nodes (both branches
recorded and the right one selected), whose derivatives are exact. Its branches
switch at fixed heights (:data:`BRANCH_HEIGHTS`), where the density jumps or kinks:
a propagator restarts there (:meth:`NRLMSISE00.kinks`).

:class:`NRLMSISE00` is the density model for :class:`~analytical_astro_prop.atmosphere.Drag`,
with the space weather from :mod:`~analytical_astro_prop.spaceweather`. It takes its
inputs as Orekit does: the day of the year and the time of day in UT1, the height and
latitude on the WGS84 ellipsoid, and the local solar time from the Sun's hour angle
(or, as an option, the mean local solar time).
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, TypeAlias, overload

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
from hybrid_variational_compiler import Node

from analytical_astro_prop.nrlmsise00_coefficients import PAVGM, PD, PDL, PDM, PMA, PS, PT, PTL, PTM
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, Value

if TYPE_CHECKING:
    from analytical_astro_prop.atmosphere import Ellipsoid
    from analytical_astro_prop.eop import EOPTable
    from analytical_astro_prop.ephemerides import JPLEphemeris
    from analytical_astro_prop.propagation import Model
    from analytical_astro_prop.spaceweather import CssiSpaceWeather

#: The 24 switches and those of the cross terms (:func:`switches`).
Switches: TypeAlias = tuple[Sequence[float], Sequence[float]]
#: A branch's result: a value, or a tuple of them.
_Branch: TypeAlias = Value | tuple[Value, ...]
#: A spline of ``1/T``: its nodes, values and second derivatives, the point and the scale.
_Profile: TypeAlias = tuple[list[Value], list[Value], list[Value], Value, Value]

# the model's own constants, approximations included
DEG_TO_RAD = 1.74533e-2
DAY_TO_RAD = 1.72142e-2
HOUR_TO_RAD = 0.2618
SEC_TO_RAD = 7.2722e-5
LAT_REF = 45.0
G_REF = 980.616
AMU = 1.66e-27
R_GAS = 831.4
H_MASS, HE_MASS, N_MASS, O_MASS, AR_MASS = 1.0, 4.0, 14.0, 16.0, 40.0
N2_MASS, O2_MASS = 2 * N_MASS, 2 * O_MASS
FLUX_REF = 150.0
ZN1 = (123.435, 110.0, 100.0, 90.0, 72.5)
ZN2 = (72.5, 55.0, 45.0, 32.5)
ZN3 = (32.5, 20.0, 15.0, 10.0, 0.0)
ZMIX = 62.5
EXP_MAX = 50.0          # the cap on the exponentials (Orekit's MIN_TEMP)

SPECIES = ("He", "O", "N2", "O2", "Ar", "H", "N", "anomalous O")


@dataclass(frozen=True, eq=False)
class Densities:
    """The atmosphere's number densities (m^-3) of :data:`SPECIES`, in that order, and
    ``mass``, the total mass density (kg/m^3) without anomalous oxygen. Numbers or graph
    nodes."""

    he: Value
    o: Value
    n2: Value
    o2: Value
    ar: Value
    h: Value
    n: Value
    anomalous_o: Value
    mass: Value

    @classmethod
    def of_species(cls, he: Value, o: Value, n2: Value, o2: Value, ar: Value, h: Value, n: Value,
                   anomalous_o: Value) -> "Densities":
        """The densities, with the total mass density from them."""
        mass = AMU * (HE_MASS * he + O_MASS * o + N2_MASS * n2 + O2_MASS * o2 + AR_MASS * ar + H_MASS * h
                      + N_MASS * n)
        return cls(he, o, n2, o2, ar, h, n, anomalous_o, mass)

    def values(self) -> tuple[Value, ...]:
        """The species' densities in the order of :data:`SPECIES`, then ``mass``."""
        return (self.he, self.o, self.n2, self.o2, self.ar, self.h, self.n, self.anomalous_o, self.mass)

_ALPHA = (-0.38, 0.0, 0.0, 0.0, 0.17, 0.0, -0.38, 0.0, 0.0)
_ALTL = (200.0, 300.0, 160.0, 250.0, 240.0, 450.0, 320.0, 450.0)

# the heights (km) at which the model switches branch, so that its density jumps (at
# ZN1[0], where the exospheric temperature's variations start, and where the mixing
# corrections of a species stop) or kinks
BRANCH_HEIGHTS = (ZN3[0], ZMIX, ZN2[0], ZN1[0], _ALTL[2], _ALTL[0], _ALTL[4], _ALTL[3], _ALTL[1],
                  _ALTL[6], _ALTL[5])


# ------------------------------------------------------------------ branches


@overload
def _gt(x: Value, y: Value, a: Callable[[], tuple[Value, ...]],
        b: Callable[[], tuple[Value, ...]]) -> tuple[Value, ...]: ...
@overload
def _gt(x: Value, y: Value, a: Callable[[], Value], b: Callable[[], Value]) -> Value: ...
def _gt(x: Value, y: Value, a: Callable[[], _Branch], b: Callable[[], _Branch]) -> _Branch:
    """``a()`` if ``x > y`` else ``b()``: one branch for numbers; for nodes both, and a
    select (with ``>``, as the original). ``a`` and ``b`` return a value or a tuple."""
    c = y - x
    if isinstance(c, Node):
        return _select(c, b(), a())
    return a() if c < 0 else b()            # x > y, exactly, for floats


@overload
def _ge(x: Value, y: Value, a: Callable[[], tuple[Value, ...]],
        b: Callable[[], tuple[Value, ...]]) -> tuple[Value, ...]: ...
@overload
def _ge(x: Value, y: Value, a: Callable[[], Value], b: Callable[[], Value]) -> Value: ...
def _ge(x: Value, y: Value, a: Callable[[], _Branch], b: Callable[[], _Branch]) -> _Branch:
    """``a()`` if ``x >= y`` else ``b()`` (see :func:`_gt`)."""
    c = x - y
    if isinstance(c, Node):
        return _select(c, a(), b())
    return a() if c >= 0 else b()           # x >= y, exactly, for floats


def _select(c: Node, a: _Branch, b: _Branch) -> _Branch:
    if isinstance(a, tuple) and isinstance(b, tuple):
        return tuple(hvc.where(c, ai, bi) for ai, bi in zip(a, b, strict=True))
    if isinstance(a, tuple) or isinstance(b, tuple):
        raise TypeError("both branches return a tuple, or neither does")
    return hvc.where(c, a, b)


def _float(v: Value) -> float:
    """A value known to be a number here (the model's inputs are all numbers or all nodes)."""
    if isinstance(v, Node):
        raise TypeError("NRLMSISE-00 inputs are all numbers or all graph nodes")
    return v


def _min(a: Value, b: Value) -> Value:
    """``a < b ? a : b`` (``FastMath.min``)."""
    return _gt(b, a, lambda: a, lambda: b)


def _max(a: Value, b: Value) -> Value:
    """``a > b ? a : b``."""
    return _gt(a, b, lambda: a, lambda: b)


# ------------------------------------------------------------------ the model


class _Model:
    """One evaluation of the model (Orekit's ``NRLMSISE00.Output``) at fixed inputs.

    ``sw`` are the 24 switches and ``swc`` those of the cross terms (:func:`switches`)."""

    def __init__(self, doy: Value, sec: Value, lat: Value, lon: Value, hl: Value, f107a: Value, f107: Value,
                 ap: Sequence[Value], sw: Sequence[float], swc: Sequence[float]) -> None:
        self.doy, self.sec, self.lat, self.lon, self.hl = doy, sec, lat, lon, hl
        self.f107a, self.f107, self.ap = f107a, f107, list(ap)
        self.sw, self.swc = sw, swc
        self.apdf = 0.0
        self.apt = 0.0
        xlat = LAT_REF if sw[2] == 0 else lat
        c2 = hvc.cos(2 * DEG_TO_RAD * xlat)
        self.glat = G_REF * (1.0 - 0.0026373 * c2)
        self.rlat = 2.0 * self.glat / (3.085462e-6 + 2.27e-9 * c2) * 1.0e-5
        latr = DEG_TO_RAD * lat
        c, s = hvc.sin(latr), hvc.cos(latr)
        self.plg: list[list[Value]] = [[0.0] * 8 for _ in range(4)]
        p = self.plg
        p[0][1] = c
        p[0][2] = (3.0 * c * p[0][1] - 1.0) / 2.0
        p[0][3] = (5.0 * c * p[0][2] - 2.0 * p[0][1]) / 3.0
        p[0][4] = (7.0 * c * p[0][3] - 3.0 * p[0][2]) / 4.0
        p[0][5] = (9.0 * c * p[0][4] - 4.0 * p[0][3]) / 5.0
        p[0][6] = (11.0 * c * p[0][5] - 5.0 * p[0][4]) / 6.0
        p[1][1] = s
        p[1][2] = 3.0 * c * p[1][1]
        p[1][3] = (5.0 * c * p[1][2] - 3.0 * p[1][1]) / 2.0
        p[1][4] = (7.0 * c * p[1][3] - 4.0 * p[1][2]) / 3.0
        p[1][5] = (9.0 * c * p[1][4] - 5.0 * p[1][3]) / 4.0
        p[1][6] = (11.0 * c * p[1][5] - 6.0 * p[1][4]) / 5.0
        p[2][2] = 3.0 * s * p[1][1]
        p[2][3] = 5.0 * c * p[2][2]
        p[2][4] = (7.0 * c * p[2][3] - 5.0 * p[2][2]) / 2.0
        p[2][5] = (9.0 * c * p[2][4] - 6.0 * p[2][3]) / 3.0
        p[2][6] = (11.0 * c * p[2][5] - 7.0 * p[2][4]) / 4.0
        p[2][7] = (13.0 * c * p[2][6] - 8.0 * p[2][5]) / 5.0
        p[3][3] = 5.0 * s * p[2][2]
        p[3][4] = 7.0 * c * p[3][3]
        p[3][5] = (9.0 * c * p[3][4] - 7.0 * p[3][3]) / 2.0
        p[3][6] = (11.0 * c * p[3][5] - 8.0 * p[3][4]) / 3.0
        if not (sw[7] == 0 and sw[8] == 0 and sw[14] == 0):
            tloc = HOUR_TO_RAD * hl
            st, ct = hvc.sin(tloc), hvc.cos(tloc)
            # as Hipparchus's SinCos.sum, twice
            s2, c2t = st * ct + ct * st, ct * ct - st * st
            s3, c3t = st * c2t + ct * s2, ct * c2t - st * s2
            self.stloc, self.ctloc, self.s2tloc, self.c2tloc = st, ct, s2, c2t
            self.s3tloc, self.c3tloc = s3, c3t
        else:
            self.stloc = self.ctloc = self.s2tloc = self.c2tloc = self.s3tloc = self.c3tloc = 0.0

    # -------------------------------------------------------------- the expansions

    def globe7(self, p: Sequence[float]) -> Value:
        """The variations of a quantity (``G(L)``): a sum of terms in latitude, the day
        of the year, local time, flux, Ap, longitude and UT. Sets ``apdf`` / ``apt``
        for :meth:`glob7s`."""
        sw, swc, plg = self.sw, self.swc, self.plg
        doy = self.doy
        t: list[Value] = [0.0] * 14
        cd32 = hvc.cos(DAY_TO_RAD * (doy - p[31]))
        cd18 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[17]))
        cd14 = hvc.cos(DAY_TO_RAD * (doy - p[13]))
        cd39 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[38]))
        df = self.f107 - self.f107a
        dfa = self.f107a - FLUX_REF
        t[0] = p[19] * df * (1.0 + p[59] * dfa) + p[20] * df * df + p[21] * dfa + p[29] * dfa * dfa
        f1 = 1.0 + (p[47] * dfa + p[19] * df + p[20] * df * df) * swc[1]
        f2 = 1.0 + (p[49] * dfa + p[19] * df + p[20] * df * df) * swc[1]
        t[1] = ((p[1] * plg[0][2] + p[2] * plg[0][4] + p[22] * plg[0][6])
                + (p[14] * plg[0][2]) * dfa * swc[1] + p[26] * plg[0][1])
        t[2] = p[18] * cd32
        t[3] = (p[15] + p[16] * plg[0][2]) * cd18
        t[4] = f1 * (p[9] * plg[0][1] + p[10] * plg[0][3]) * cd14
        t[5] = p[37] * plg[0][1] * cd39
        if sw[7] != 0:
            t71 = (p[11] * plg[1][2]) * cd14 * swc[5]
            t72 = (p[12] * plg[1][2]) * cd14 * swc[5]
            t[6] = f2 * ((p[3] * plg[1][1] + p[4] * plg[1][3] + p[27] * plg[1][5] + t71) * self.ctloc
                         + (p[6] * plg[1][1] + p[7] * plg[1][3] + p[28] * plg[1][5] + t72) * self.stloc)
        if sw[8] != 0:
            t81 = (p[23] * plg[2][3] + p[35] * plg[2][5]) * cd14 * swc[5]
            t82 = (p[33] * plg[2][3] + p[36] * plg[2][5]) * cd14 * swc[5]
            t[7] = f2 * ((p[5] * plg[2][2] + p[41] * plg[2][4] + t81) * self.c2tloc
                         + (p[8] * plg[2][2] + p[42] * plg[2][4] + t82) * self.s2tloc)
        if sw[14] != 0:
            t[13] = f2 * ((p[39] * plg[3][3] + (p[93] * plg[3][4] + p[46] * plg[3][6]) * cd14 * swc[5])
                          * self.s3tloc
                          + (p[40] * plg[3][3] + (p[94] * plg[3][4] + p[48] * plg[3][6]) * cd14 * swc[5])
                          * self.c3tloc)
        if sw[9] == -1:
            if p[51] != 0:
                exp1 = hvc.exp(-10800.0 * abs(p[51]) / (1.0 + p[138] * (LAT_REF - abs(self.lat))))
                p24 = max(p[24], 1.0e-4)
                self.apt = self._sg0(_min(exp1, 0.99999), p24, p[25])
                t[8] = self.apt * (p[50] + p[96] * plg[0][2] + p[54] * plg[0][4]
                                   + (p[125] * plg[0][1] + p[126] * plg[0][3] + p[127] * plg[0][5]) * cd14 * swc[5]
                                   + (p[128] * plg[1][1] + p[129] * plg[1][3] + p[130] * plg[1][5]) * swc[7]
                                   * hvc.cos(HOUR_TO_RAD * (self.hl - p[131])))
        else:
            apd = self.ap[0] - 4.0
            p44 = 1.0e-5 if p[43] < 0.0 else p[43]
            p45 = p[44]
            self.apdf = apd + (p45 - 1.0) * (apd + (hvc.exp(-p44 * apd) - 1.0) / p44)
            if sw[9] != 0:
                t[8] = self.apdf * (p[32] + p[45] * plg[0][2] + p[34] * plg[0][4]
                                    + (p[100] * plg[0][1] + p[101] * plg[0][3] + p[102] * plg[0][5]) * cd14 * swc[5]
                                    + (p[121] * plg[1][1] + p[122] * plg[1][3] + p[123] * plg[1][5]) * swc[7]
                                    * hvc.cos(HOUR_TO_RAD * (self.hl - p[124])))
        if sw[10] != 0:
            lonr = DEG_TO_RAD * self.lon
            clon, slon = hvc.cos(lonr), hvc.sin(lonr)
            if sw[11] != 0:
                t[10] = (1.0 + p[80] * dfa * swc[1]) * (
                    (p[64] * plg[1][2] + p[65] * plg[1][4] + p[66] * plg[1][6]
                     + p[103] * plg[1][1] + p[104] * plg[1][3] + p[105] * plg[1][5]
                     + (p[109] * plg[1][1] + p[110] * plg[1][3] + p[111] * plg[1][5]) * swc[5] * cd14) * clon
                    + (p[90] * plg[1][2] + p[91] * plg[1][4] + p[92] * plg[1][6]
                       + p[106] * plg[1][1] + p[107] * plg[1][3] + p[108] * plg[1][5]
                       + (p[112] * plg[1][1] + p[113] * plg[1][3] + p[114] * plg[1][5]) * swc[5] * cd14) * slon)
            if sw[12] != 0:
                t[11] = ((1.0 + p[95] * plg[0][1]) * (1.0 + p[81] * dfa * swc[1])
                         * (1.0 + p[119] * plg[0][1] * swc[5] * cd14)
                         * (p[68] * plg[0][1] + p[69] * plg[0][3] + p[70] * plg[0][5])
                         * hvc.cos(SEC_TO_RAD * (self.sec - p[71])))
                t[11] = t[11] + swc[11] * (1.0 + p[137] * dfa * swc[1]) * (
                    p[76] * plg[2][3] + p[77] * plg[2][5] + p[78] * plg[2][7]) * hvc.cos(
                    SEC_TO_RAD * (self.sec - p[79]) + 2.0 * lonr)
            if sw[13] != 0:
                if sw[9] == -1:
                    if p[51] != 0.0:
                        apt = self.apt
                        t[12] = (apt * swc[11] * (1.0 + p[132] * plg[0][1])
                                 * (p[52] * plg[1][2] + p[98] * plg[1][4] + p[67] * plg[1][6])
                                 * hvc.cos(DEG_TO_RAD * (self.lon - p[97]))
                                 + apt * swc[11] * swc[5] * cd14
                                 * (p[133] * plg[1][1] + p[134] * plg[1][3] + p[135] * plg[1][5])
                                 * hvc.cos(DEG_TO_RAD * (self.lon - p[136]))
                                 + apt * swc[12]
                                 * (p[55] * plg[0][1] + p[56] * plg[0][3] + p[57] * plg[0][5])
                                 * hvc.cos(SEC_TO_RAD * (self.sec - p[58])))
                else:
                    apdf = self.apdf
                    t[12] = (apdf * swc[11] * (1.0 + p[120] * plg[0][1])
                             * ((p[60] * plg[1][2] + p[61] * plg[1][4] + p[62] * plg[1][6])
                                * hvc.cos(DEG_TO_RAD * (self.lon - p[63])))
                             + apdf * swc[11] * swc[5] * cd14
                             * (p[115] * plg[1][1] + p[116] * plg[1][3] + p[117] * plg[1][5])
                             * hvc.cos(DEG_TO_RAD * (self.lon - p[118]))
                             + apdf * swc[12]
                             * (p[83] * plg[0][1] + p[84] * plg[0][3] + p[85] * plg[0][5])
                             * hvc.cos(SEC_TO_RAD * (self.sec - p[75])))
        tinf = p[30]
        for i in range(14):
            if sw[i + 1] != 0:
                tinf = tinf + abs(sw[i + 1]) * t[i]
        return tinf

    def glob7s(self, p: Sequence[float]) -> Value:
        """The variations of the lower atmosphere's quantities (``G(L)``, shorter)."""
        sw, swc, plg = self.sw, self.swc, self.plg
        doy = self.doy
        t: list[Value] = [0.0] * 14
        cd32 = hvc.cos(DAY_TO_RAD * (doy - p[31]))
        cd18 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[17]))
        cd14 = hvc.cos(DAY_TO_RAD * (doy - p[13]))
        cd39 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[38]))
        t[0] = p[21] * (self.f107a - FLUX_REF)
        t[1] = (p[1] * plg[0][2] + p[2] * plg[0][4] + p[22] * plg[0][6]
                + p[26] * plg[0][1] + p[14] * plg[0][3] + p[59] * plg[0][5])
        t[2] = (p[18] + p[47] * plg[0][2] + p[29] * plg[0][4]) * cd32
        t[3] = (p[15] + p[16] * plg[0][2] + p[30] * plg[0][4]) * cd18
        t[4] = (p[9] * plg[0][1] + p[10] * plg[0][3] + p[20] * plg[0][5]) * cd14
        t[5] = (p[37] * plg[0][1]) * cd39
        if sw[7] != 0:
            t71 = p[11] * plg[1][2] * cd14 * swc[5]
            t72 = p[12] * plg[1][2] * cd14 * swc[5]
            t[6] = ((p[3] * plg[1][1] + p[4] * plg[1][3] + t71) * self.ctloc
                    + (p[6] * plg[1][1] + p[7] * plg[1][3] + t72) * self.stloc)
        if sw[8] != 0:
            t81 = (p[23] * plg[2][3] + p[35] * plg[2][5]) * cd14 * swc[5]
            t82 = (p[33] * plg[2][3] + p[36] * plg[2][5]) * cd14 * swc[5]
            t[7] = ((p[5] * plg[2][2] + p[41] * plg[2][4] + t81) * self.c2tloc
                    + (p[8] * plg[2][2] + p[42] * plg[2][4] + t82) * self.s2tloc)
        if sw[14] != 0:
            t[13] = p[39] * plg[3][3] * self.s3tloc + p[40] * plg[3][3] * self.c3tloc
        if sw[9] == 1:
            t[8] = self.apdf * (p[32] + p[45] * plg[0][2] * swc[2])
        elif sw[9] == -1:
            t[8] = self.apt * (p[50] + p[96] * plg[0][2] * swc[2])
        if not (sw[10] == 0 or sw[11] == 0):
            lonr = DEG_TO_RAD * self.lon
            t[10] = (1.0 + plg[0][1] * (p[80] * swc[5] * hvc.cos(DAY_TO_RAD * (doy - p[81]))
                                        + p[85] * swc[6] * hvc.cos(2.0 * DAY_TO_RAD * (doy - p[86])))
                     + p[83] * swc[3] * hvc.cos(DAY_TO_RAD * (doy - p[84]))
                     + p[87] * swc[4] * hvc.cos(2.0 * DAY_TO_RAD * (doy - p[88]))) * (
                (p[64] * plg[1][2] + p[65] * plg[1][4] + p[66] * plg[1][6]
                 + p[74] * plg[1][1] + p[75] * plg[1][3] + p[76] * plg[1][5]) * hvc.cos(lonr)
                + (p[90] * plg[1][2] + p[91] * plg[1][4] + p[92] * plg[1][6]
                   + p[77] * plg[1][1] + p[78] * plg[1][3] + p[79] * plg[1][5]) * hvc.sin(lonr))
        gl = 0.0
        for i in range(14):
            if sw[i + 1] != 0:
                gl = gl + abs(sw[i + 1]) * t[i]
        return gl

    def _sg0(self, ex: Value, p24: Value, p25: Value) -> Value:
        """The Ap term's weighting of the past Ap values (switch 9 = -1)."""
        g = [self._g0(self.ap[i], p24, p25) for i in range(1, 7)]
        ex2 = ex * ex
        ex3 = ex * ex2
        ex4 = ex2 * ex2
        ex8 = ex4 * ex4
        ex12 = ex4 * ex8
        g234 = g[1] * ex + g[2] * ex2 + g[3] * ex3
        g56 = g[4] * ex4 + g[5] * ex12
        ex19 = ex3 * ex4 * ex12
        omex = 1.0 - ex
        sumex = 1.0 + (1.0 - ex19) / omex * hvc.sqrt(ex)
        return (g[0] + (g234 + g56 * (1.0 - ex8) / omex)) / sumex

    @staticmethod
    def _g0(ap: Value, p24: Value, p25: Value) -> Value:
        am4 = ap - 4.0
        return am4 + (p25 - 1.0) * (am4 + (hvc.exp(-p24 * am4) - 1.0) / p24)

    # -------------------------------------------------------------- profiles

    @staticmethod
    def _ccor(alt: Value, r: Value, h1: Value, zh: Value) -> Value:
        """The chemistry / dissociation correction."""
        e = (alt - zh) / h1
        return _gt(e, 70.0, lambda: 1.0,
                   lambda: _gt(-70.0, e, lambda: hvc.exp(r), lambda: hvc.exp(r / (1.0 + hvc.exp(e)))))

    @staticmethod
    def _ccor2(alt: Value, r: Value, h1: Value, zh: Value, h2: Value) -> Value:
        """The O and O2 chemistry / dissociation correction."""
        e1 = (alt - zh) / h1
        e2 = (alt - zh) / h2
        if not isinstance(e1, Node) and not isinstance(e2, Node):
            if e1 > 70.0 or e2 > 70.0:
                return 1.0
            if e1 < -70.0 and e2 < -70.0:
                return hvc.exp(r)
            return hvc.exp(r / (1.0 + 0.5 * (math.exp(e1) + math.exp(e2))))
        e = hvc.maximum(e1, e2)
        mid = hvc.exp(r / (1.0 + 0.5 * (hvc.exp(e1) + hvc.exp(e2))))
        return _gt(e, 70.0, lambda: 1.0, lambda: _gt(-70.0, e, lambda: hvc.exp(r), lambda: mid))

    def _scalh(self, alt: Value, xm: Value, temp: Value) -> Value:
        denom = 1.0 + alt / self.rlat
        return R_GAS * temp / (self.glat / (denom * denom) * xm)

    @staticmethod
    def _dnet(dd: Value, dm: Value, zhm: Value, xmm: Value, xm: Value) -> Value:
        """The turbopause correction: diffusive ``dd`` and mixed ``dm`` densities joined."""
        if not isinstance(dd, Node) and not isinstance(dm, Node) and not (dm > 0 and dd > 0):
            if dd == 0 and dm == 0:
                return 1.0
            if dm == 0:
                return dd
            if dd == 0:
                return dm
        a = zhm / (xmm - xm)
        ylog = a * hvc.log(dm / dd)
        return _gt(-10.0, ylog, lambda: dd,
                   lambda: _gt(ylog, 10.0, lambda: dm, lambda: dd * (1.0 + hvc.exp(ylog)) ** (1.0 / a)))

    def _galt(self, alt: Value) -> Value:
        r = 1.0 + alt / self.rlat
        return self.glat / (r * r)

    def _zeta(self, zz: Value, zl: Value) -> Value:
        return (zz - zl) * (self.rlat + zl) / (self.rlat + zz)

    @staticmethod
    def _spline(x: Sequence[Value], y: Sequence[Value], yp1: Value, ypn: Value) -> list[Value]:
        """Second derivatives of the cubic spline through ``(x, y)`` with end slopes."""
        n = len(x)
        y2: list[Value] = [0.0] * n
        u: list[Value] = [0.0] * n
        y2[0] = -0.5
        u[0] = (3.0 / (x[1] - x[0])) * ((y[1] - y[0]) / (x[1] - x[0]) - yp1)
        for i in range(1, n - 1):
            sig = (x[i] - x[i - 1]) / (x[i + 1] - x[i - 1])
            p = sig * y2[i - 1] + 2.0
            y2[i] = (sig - 1.0) / p
            u[i] = (6.0 * ((y[i + 1] - y[i]) / (x[i + 1] - x[i]) - (y[i] - y[i - 1]) / (x[i] - x[i - 1]))
                    / (x[i + 1] - x[i - 1]) - sig * u[i - 1]) / p
        qn = 0.5
        un = (3.0 / (x[n - 1] - x[n - 2])) * (ypn - (y[n - 1] - y[n - 2]) / (x[n - 1] - x[n - 2]))
        y2[n - 1] = (un - qn * u[n - 2]) / (qn * y2[n - 2] + 1.0)
        for k in range(n - 2, -1, -1):
            y2[k] = y2[k] * y2[k + 1] + u[k]
        return y2

    @staticmethod
    def _splint(xa: Sequence[Value], ya: Sequence[Value], y2a: Sequence[Value], x: Value) -> Value:
        """The spline at ``x`` (on the interval holding it, the end ones extended)."""
        def piece(lo: int) -> Value:
            h = xa[lo + 1] - xa[lo]
            a = (xa[lo + 1] - x) / h
            b = (x - xa[lo]) / h
            return (a * ya[lo] + b * ya[lo + 1]
                    + ((a * a * a - a) * y2a[lo] + (b * b * b - b) * y2a[lo + 1]) * h * h / 6.0)
        n = len(xa)
        if not isinstance(x, Node):
            lo, hi = 0, n - 1
            while hi - lo > 1:
                k = (hi + lo) >> 1
                if _float(xa[k]) > x:
                    hi = k
                else:
                    lo = k
            return piece(lo)
        out = piece(0)
        for k in range(1, n - 1):
            out = _gt(xa[k], x, lambda o=out: o, lambda k=k: piece(k))
        return out

    @staticmethod
    def _splini(xa: Sequence[Value], ya: Sequence[Value], y2a: Sequence[Value], x: Value) -> Value:
        """The spline's integral from ``xa[0]`` to ``x``."""
        n = len(xa)
        yi = 0.0
        for lo in range(n - 1):
            hi = lo + 1

            def term(lo: int = lo, hi: int = hi) -> Value:
                # x up to xa[hi] (the original's x < xa[hi], the same value at the
                # knot), so that at a knot the left interval carries the derivative
                xx = x if hi == n - 1 else _ge(xa[hi], x, lambda: x, lambda: xa[hi])
                h = xa[hi] - xa[lo]
                a = (xa[hi] - xx) / h
                b = (xx - xa[lo]) / h
                a2, b2 = a * a, b * b
                return ((1.0 - a2) * ya[lo] / 2.0 + b2 * ya[hi] / 2.0
                        + ((-(1.0 + a2 * a2) / 4.0 + a2 / 2.0) * y2a[lo]
                           + (b2 * b2 / 4.0 - b2 / 2.0) * y2a[hi]) * h * h / 6.0) * h
            if not isinstance(x, Node):
                if not x > _float(xa[lo]):
                    break
                yi = yi + term()
            else:
                yi = yi + _gt(x, xa[lo], term, lambda: 0.0)
        return yi

    def _profile(self, zn: Sequence[Value], tn: Sequence[Value], tgn: Sequence[Value], z: Value) -> _Profile:
        """The spline of ``1/T`` over the nodes ``zn`` (temperatures ``tn``, end
        gradients ``tgn``) at ``z``: ``(xs, ys, y2, x, zgdif)``."""
        mn = len(zn)
        zgdif = self._zeta(zn[mn - 1], zn[0])
        xs = [self._zeta(zn[k], zn[0]) / zgdif for k in range(mn)]
        ys = [1.0 / tn[k] for k in range(mn)]
        q = (self.rlat + zn[mn - 1]) / (self.rlat + zn[0])
        yd1 = -tgn[0] / (tn[0] * tn[0]) * zgdif
        yd2 = -tgn[1] / (tn[mn - 1] * tn[mn - 1]) * zgdif * q * q
        y2 = self._spline(xs, ys, yd1, yd2)
        x = self._zeta(z, zn[0]) / zgdif
        return xs, ys, y2, x, zgdif

    def densu(self, alt: Value, dlb: Value, tinf: Value, tlb: Value, xm: Value, alpha: Value, zlb: Value,
              s2: Value) -> Value:
        """The density (or with ``xm = 0`` the temperature) at ``alt`` of a species of
        mass ``xm`` in diffusive equilibrium: the Bates profile above ``ZN1[0]``, a
        spline of the temperature below."""
        z = _max(alt, ZN1[0])
        zg2 = self._zeta(z, zlb)
        tt = tinf - (tinf - tlb) * hvc.exp(-s2 * zg2)
        ta = tt

        def below() -> tuple[Value, _Profile]:
            p = (self.rlat + zlb) / (self.rlat + ZN1[0])
            dta = (tinf - ta) * s2 * p * p
            tn = [ta, *self.meso_tn1[1:]]
            sp = self._profile(ZN1, tn, [dta, self.meso_tgn1[1]], _max(alt, ZN1[-1]))
            return 1.0 / self._splint(*sp[:4]), sp
        lower = None
        if isinstance(alt, Node) or alt < ZN1[0]:
            lower = below()
        tz = tt if lower is None else _gt(ZN1[0], alt, lambda: lower[0], lambda: tt)
        if xm == 0:
            return tz
        glb = self._galt(zlb)
        gamma = xm * glb / (R_GAS * s2 * tinf)
        e = hvc.exp(-s2 * gamma * zg2)
        if isinstance(e, Node):
            expl = _min(EXP_MAX, e)
            dens = dlb * expl * (tlb / tt) ** (1.0 + alpha + gamma)
        else:
            expl = EXP_MAX if _float(tt) <= 0 else min(EXP_MAX, e)
            dens = dlb * expl * (tlb / tt) ** (1.0 + alpha + gamma)
            if not math.isfinite(dens):
                if expl < EXP_MAX:
                    dens = dlb * math.exp(math.log(tlb / tt) * (1.0 + alpha + gamma) - s2 * gamma * zg2)
                else:
                    raise ArithmeticError("infinite NRLMSISE-00 density")
        if lower is None:
            return dens
        tzl, (xs, ys, y2, x, zgdif) = lower

        def corrected() -> Value:
            gamma2 = xm * self._galt(ZN1[0]) * zgdif / R_GAS
            yi = self._splini(xs, ys, y2, x)
            if isinstance(yi, Node) or isinstance(tzl, Node):
                expl2 = _min(EXP_MAX, gamma2 * yi)
            else:
                expl2 = EXP_MAX if tzl <= 0 else min(EXP_MAX, _float(gamma2 * yi))
            return dens * (ta / tzl) ** (1.0 + alpha) * hvc.exp(-expl2)
        return _gt(ZN1[0], alt, corrected, lambda: dens)

    def densm(self, alt: Value, d0: Value, xm: Value, tn2: Sequence[Value], tgn2: Sequence[Value],
              tn3: Sequence[Value], tgn3: Sequence[Value]) -> Value:
        """The density (or with ``xm = 0`` the temperature) below ``ZN2[0]``: splines of
        the temperature over ``ZN2`` and below ``ZN3[0]`` over ``ZN3``."""
        dens = d0
        z = _max(alt, ZN2[-1])
        xs, ys, y2, x, zgdif = self._profile(ZN2, tn2, tgn2, z)
        tz = 1.0 / self._splint(xs, ys, y2, x)
        if xm != 0.0:
            gamm = xm * self._galt(ZN2[0]) * zgdif / R_GAS
            expl = _min(EXP_MAX, gamm * self._splini(xs, ys, y2, x))
            dens = dens * (tn2[0] / tz) * hvc.exp(-expl)

        def stratosphere() -> Value:
            xs, ys, y2, x, zgdif = self._profile(ZN3, tn3, tgn3, alt)
            tz3 = 1.0 / self._splint(xs, ys, y2, x)
            if xm == 0.0:
                return tz3
            gamm = xm * self._galt(ZN3[0]) * zgdif / R_GAS
            expl = _min(EXP_MAX, gamm * self._splini(xs, ys, y2, x))
            return dens * (tn3[0] / tz3) * hvc.exp(-expl)
        return _gt(alt, ZN3[0], lambda: tz if xm == 0.0 else dens, stratosphere)

    # -------------------------------------------------------------- the atmosphere

    def gts7(self, alt: Value) -> Densities:
        """The densities above ``ZN2[0]``, and what :meth:`gtd7` needs below it."""
        sw = self.sw
        xmm = PDM[2][4]
        tinf = _gt(alt, ZN1[0], lambda: PTM[0] * PT[0] * (1.0 + sw[16] * self.globe7(PT)),
                   lambda: PTM[0] * PT[0])
        g0 = _gt(alt, ZN1[4], lambda: PTM[3] * PS[0] * (1.0 + sw[19] * self.globe7(PS)),
                 lambda: PTM[3] * PS[0])
        tlb = PTM[1] * PD[3][0] * (1.0 + sw[17] * self.globe7(PD[3]))
        s = g0 / (tinf - tlb)
        tn1: list[Value] = [0.0, PTM[6] * PTL[0][0], PTM[2] * PTL[1][0], PTM[7] * PTL[2][0], PTM[4] * PTL[3][0]]
        tgn1 = PTM[8] * PMA[8][0]

        def below300() -> tuple[Value, Value, Value, Value, Value]:
            r = PTM[4] * PTL[3][0]
            t1 = tn1[1] / (1.0 - sw[18] * self.glob7s(PTL[0]))
            t2 = tn1[2] / (1.0 - sw[18] * self.glob7s(PTL[1]))
            t3 = tn1[3] / (1.0 - sw[18] * self.glob7s(PTL[2]))
            t4 = tn1[4] / (1.0 - sw[18] * sw[20] * self.glob7s(PTL[3]))
            g = tgn1 * (1.0 + sw[18] * sw[20] * self.glob7s(PMA[8]))
            g = g * t4 * t4 / (r * r)
            return t1, t2, t3, t4, g
        t1, t2, t3, t4, tgn1 = _gt(300.0, alt, below300, lambda: (*tn1[1:], tgn1))
        self.meso_tn1: list[Value] = [0.0, t1, t2, t3, t4]
        self.meso_tgn1: list[Value] = [0.0, tgn1]
        zlb = PTM[5]

        def densu(z: Value, dlb: Value, xm: Value, alpha: Value, t_inf: Value = tinf, t_lb: Value = tlb) -> Value:
            return self.densu(z, dlb, t_inf, t_lb, xm, alpha, zlb, s)

        def species(pd: Sequence[float], pdm: Sequence[float], mass: float, alpha: Value) -> tuple[Value, Value]:
            """The diffusive density at the base ``ZLB`` and at ``alt``."""
            g = sw[21] * self.globe7(pd)
            db = pdm[0] * hvc.exp(g) * pd[0]
            return db, densu(alt, db, mass, alpha)

        # N2
        db28, dd = species(PD[2], PDM[2], N2_MASS, _ALPHA[2])
        zhf = PDL[1][24] * (1.0 + sw[5] * PDL[0][24] * hvc.sin(DEG_TO_RAD * self.lat)
                            * hvc.cos(DAY_TO_RAD * (self.doy - PT[13])))
        zh28 = PDM[2][2] * zhf
        zhm28 = PDM[2][3] * PDL[1][5]
        b28 = densu(zh28, db28, N2_MASS - xmm, _ALPHA[2] - 1.0)
        self.dm28 = densu(alt, b28, xmm, _ALPHA[2])
        if sw[15] != 0:
            dd = _gt(alt, _ALTL[2], lambda dd=dd: dd, lambda dd=dd: self._dnet(dd, self.dm28, zhm28, xmm, N2_MASS))
        n2 = dd

        # He
        db04, dd = species(PD[0], PDM[0], HE_MASS, _ALPHA[0])

        def mixed_he(dd: Value = dd) -> Value:
            b04 = densu(PDM[0][2], db04, HE_MASS - xmm, _ALPHA[0] - 1.0)
            dm04 = densu(alt, b04, xmm, 0.0)
            net = self._dnet(dd, dm04, zhm28, xmm, HE_MASS)
            rl = hvc.log(b28 * PDM[0][1] / b04)
            return net * self._ccor(alt, rl, PDM[0][5] * PDL[1][1], PDM[0][4] * PDL[1][0])
        if sw[15] != 0:
            dd = _gt(alt, _ALTL[0], lambda dd=dd: dd, mixed_he)
        he = dd

        # O
        db16, dd = species(PD[1], PDM[1], O_MASS, _ALPHA[1])

        def mixed_o(dd: Value = dd) -> Value:
            b16 = densu(PDM[1][2], db16, O_MASS - xmm, _ALPHA[1] - 1.0)
            dm16 = densu(alt, b16, xmm, 0.0)
            net = self._dnet(dd, dm16, zhm28, xmm, O_MASS)
            rl = PDM[1][1] * PDL[1][16] * (1.0 + sw[1] * PDL[0][23] * (self.f107a - FLUX_REF))
            net = net * self._ccor2(alt, rl, PDM[1][5] * PDL[1][3], PDM[1][4] * PDL[1][2],
                                    PDM[1][5] * PDL[1][4])
            return net * self._ccor(alt, PDM[1][3] * PDL[1][14], PDM[1][7] * PDL[1][13], PDM[1][6] * PDL[1][12])
        if sw[15] != 0:
            dd = _gt(alt, _ALTL[1], lambda dd=dd: dd, mixed_o)
        o = dd

        # O2
        db32, dd = species(PD[4], PDM[3], O2_MASS, _ALPHA[3])
        if sw[15] != 0:
            def mixed_o2(dd: Value = dd) -> Value:
                b32 = densu(PDM[3][2], db32, O2_MASS - xmm, _ALPHA[3] - 1.0)
                dm32 = densu(alt, b32, xmm, 0.0)
                net = self._dnet(dd, dm32, zhm28, xmm, O2_MASS)
                rl = hvc.log(b28 * PDM[3][1] / b32)
                return net * self._ccor(alt, rl, PDM[3][5] * PDL[1][7], PDM[3][4] * PDL[1][6])
            dd = _gt(alt, _ALTL[3], lambda dd=dd: dd, mixed_o2)
            rc32 = PDM[3][3] * PDL[1][23] * (1.0 + sw[1] * PDL[0][23] * (self.f107a - FLUX_REF))
            dd = dd * self._ccor2(alt, rc32, PDM[3][7] * PDL[1][22], PDM[3][6] * PDL[1][21],
                                  PDM[3][7] * PDL[0][22])
        o2 = dd

        # Ar
        db40, dd = species(PD[5], PDM[4], AR_MASS, _ALPHA[4])

        def mixed_ar(dd: Value = dd) -> Value:
            b40 = densu(PDM[4][2], db40, AR_MASS - xmm, _ALPHA[4] - 1.0)
            dm40 = densu(alt, b40, xmm, 0.0)
            net = self._dnet(dd, dm40, zhm28, xmm, AR_MASS)
            rl = hvc.log(b28 * PDM[4][1] / b40)
            return net * self._ccor(alt, rl, PDM[4][5] * PDL[1][9], PDM[4][4] * PDL[1][8])
        if sw[15] != 0:
            dd = _gt(alt, _ALTL[4], lambda dd=dd: dd, mixed_ar)
        ar = dd

        # H
        db01, dd = species(PD[6], PDM[5], H_MASS, _ALPHA[6])

        def mixed_h(dd: Value = dd) -> Value:
            b01 = densu(PDM[5][2], db01, H_MASS - xmm, _ALPHA[6] - 1.0)
            dm01 = densu(alt, b01, xmm, 0.0)
            net = self._dnet(dd, dm01, zhm28, xmm, H_MASS)
            rl = hvc.log(b28 * PDM[5][1] * math.sqrt(PDL[1][17] * PDL[1][17]) / b01)
            net = net * self._ccor(alt, rl, PDM[5][5] * PDL[1][11], PDM[5][4] * PDL[1][10])
            return net * self._ccor(alt, PDM[5][3] * PDL[1][20], PDM[5][7] * PDL[1][19], PDM[5][6] * PDL[1][18])
        if sw[15] != 0:
            dd = _gt(alt, _ALTL[6], lambda dd=dd: dd, mixed_h)
        h = dd

        # N
        db14, dd = species(PD[7], PDM[6], N_MASS, _ALPHA[7])

        def mixed_n(dd: Value = dd) -> Value:
            b14 = densu(PDM[6][2], db14, N_MASS - xmm, _ALPHA[7] - 1.0)
            dm14 = densu(alt, b14, xmm, 0.0)
            net = self._dnet(dd, dm14, zhm28, xmm, N_MASS)
            rl = hvc.log(b28 * PDM[6][1] * PDL[0][2] / b14)
            net = net * self._ccor(alt, rl, PDM[6][5] * PDL[0][1], PDM[6][4] * PDL[0][0])
            return net * self._ccor(alt, PDM[6][3] * PDL[0][5], PDM[6][7] * PDL[0][4], PDM[6][6] * PDL[0][3])
        if sw[15] != 0:
            dd = _gt(alt, _ALTL[7], lambda dd=dd: dd, mixed_n)
        n = dd

        # anomalous O
        g16h = sw[21] * self.globe7(PD[8])
        db16h = PDM[7][0] * hvc.exp(g16h) * PD[8][0]
        tho = PDM[7][9] * PDL[0][6]
        dd = densu(alt, db16h, O_MASS, _ALPHA[8], t_inf=tho, t_lb=tho)
        zsht = PDM[7][5]
        zmho = PDM[7][4]
        zsho = self._scalh(zmho, O_MASS, tho)
        anomalous_o = dd * hvc.exp(-zsht / zsho * (hvc.exp((zmho - alt) / zsht) - 1.0))

        cm3 = 1.0e6     # per cm^3 to per m^3
        return Densities.of_species(he * cm3, o * cm3, n2 * cm3, o2 * cm3, ar * cm3, h * cm3, n * cm3,
                                    anomalous_o * cm3)

    def gtd7(self, alt: Value) -> Densities:
        """The densities at ``alt`` (km): :meth:`gts7`, and below ``ZN2[0]`` the lower
        atmosphere's profiles. The total mass leaves anomalous O out."""
        altt = _gt(alt, ZN2[0], lambda: alt, lambda: ZN2[0])
        up = self.gts7(altt)
        if not isinstance(alt, Node) and alt >= ZN2[0]:
            return up
        low = self._lower(alt, up)
        if not isinstance(alt, Node):
            return low
        return Densities(*(hvc.where(alt - ZN2[0], a, b) for a, b in zip(up.values(), low.values(), strict=True)))

    def _lower(self, alt: Value, up: Densities) -> Densities:
        sw = self.sw
        r = PMA[2][0] * PAVGM[2]
        tgn2: list[Value] = [self.meso_tgn1[1], 0.0]
        tn2: list[Value] = [self.meso_tn1[4], 0.0, 0.0, 0.0]
        tn2[1] = PMA[0][0] * PAVGM[0] / (1.0 - sw[20] * self.glob7s(PMA[0]))
        tn2[2] = PMA[1][0] * PAVGM[1] / (1.0 - sw[20] * self.glob7s(PMA[1]))
        tn2[3] = PMA[2][0] * PAVGM[2] / (1.0 - sw[20] * sw[22] * self.glob7s(PMA[2]))
        tgn2[1] = (PMA[9][0] * PAVGM[8] * (1.0 + sw[20] * sw[22] * self.glob7s(PMA[9]))
                   * tn2[3] * tn2[3] / (r * r))
        tn3: list[Value] = [tn2[3], 0.0, 0.0, 0.0, 0.0]
        tgn3: list[Value] = [0.0, 0.0]
        if isinstance(alt, Node) or alt <= ZN3[0]:
            q = PMA[6][0] * PAVGM[6]
            tgn3[0] = tgn2[1]
            for k in range(1, 5):
                tn3[k] = PMA[k + 2][0] * PAVGM[k + 2] / (1.0 - sw[22] * self.glob7s(PMA[k + 2]))
            tgn3[1] = PMA[7][0] * PAVGM[7] * (1.0 + sw[22] * self.glob7s(PMA[7])) * tn3[4] * tn3[4] / (q * q)
        dmc = _gt(alt, ZMIX, lambda: 1.0 - (ZN2[0] - alt) / (ZN2[0] - ZMIX), lambda: 0.0)
        dz28 = up.n2
        dm28m = self.dm28 * 1.0e6
        dmr = dz28 / dm28m - 1.0
        n2 = self.densm(alt, dm28m, PDM[2][4], tn2, tgn2, tn3, tgn3) * (1.0 + dmr * dmc)

        def mixed(above: Value, k: int) -> Value:
            dmr = above / (dz28 * PDM[k][1]) - 1.0
            return n2 * PDM[k][1] * (1.0 + dmr * dmc)
        return Densities.of_species(he=mixed(up.he, 0), o=0.0, n2=n2, o2=mixed(up.o2, 3), ar=mixed(up.ar, 4),
                                    h=0.0, n=0.0, anomalous_o=0.0)


def switches(changes: Mapping[int, int] | None = None) -> tuple[list[int], list[int]]:
    """``(sw, swc)``: the 24 switches and those of the cross terms, all on (Orekit's
    default), but for ``changes``, a dict such as ``{9: -1}`` (the Ap history instead
    of the daily Ap), set as Orekit's ``withSwitch`` sets them."""
    sw, swc = [1] * 24, [1] * 24
    for k, v in (changes or {}).items():
        if not 1 <= k <= 23:
            raise ValueError(f"no switch {k}")
        if k == 9:
            sw[k] = v if v in (-1, 1) else 0
            swc[k] = 1 if abs(v) in (1, 2) else 0
        else:
            sw[k] = 1 if v == 1 else 0
            swc[k] = 1 if v > 0 else 0
    return sw, swc


def model(doy: Value, sec: Value, lat: Value, lon: Value, lst: Value, f107a: Value, f107: Value, ap: Sequence[Value],
          alt: Value, sw: Switches | None = None) -> Densities:
    """The atmosphere at geodetic height ``alt`` (km), latitude ``lat`` and longitude
    ``lon`` (degrees), on day ``doy`` of the year at ``sec`` seconds of the day (UT),
    local solar time ``lst`` (hours), with the 81-day average and the previous day's
    F10.7 and the Ap values ``ap`` (seven: the daily Ap, then the 3-hourly history, see
    :meth:`~analytical_astro_prop.spaceweather.CssiSpaceWeather.ap`), and the switches
    ``sw`` (:func:`switches`): the species' number densities (m^-3) and the total mass
    density (kg/m^3) without anomalous oxygen (``gtd7``). Numbers or graph nodes."""
    return _Model(doy, sec, lat, lon, lst, f107a, f107, ap, *(sw or switches())).gtd7(alt)


def density(doy: Value, sec: Value, lat: Value, lon: Value, lst: Value, f107a: Value, f107: Value, ap: Sequence[Value],
            alt: Value, sw: Switches | None = None) -> Value:
    """The total mass density (kg/m^3) with anomalous oxygen (``gtd7d``), the drag's,
    at the inputs of :func:`model`."""
    d = model(doy, sec, lat, lon, lst, f107a, f107, ap, alt, sw)
    return d.mass + AMU * O_MASS * d.anomalous_o


# ------------------------------------------------------------------ the density model


def local_solar_time(r: Sequence[Value], sun: Sequence[Value]) -> Value:
    """The apparent local solar time (hours) at ``r`` with the Sun at ``sun``, both
    Earth-fixed: the Sun's hour angle (Orekit's ``localSolarTime``, ``APPARENT``)."""
    y = sun[0] * r[1] - sun[1] * r[0]
    x = sun[0] * r[0] + sun[1] * r[1]
    return (math.pi + hvc.atan2(y, x)) * (12.0 / math.pi)


def mean_solar_time(sec: Value, lon: Value) -> Value:
    """The mean local solar time (hours): UT ``sec`` (seconds since 0h UT1) plus the
    longitude ``lon`` (degrees), in [0, 24) (Orekit's ``MEAN``)."""
    lst = sec / 3600.0 + lon / 15.0
    if not isinstance(lst, Node):
        return lst - 24.0 * math.floor(lst / 24.0)
    return hvc.where(lst - 24.0, lst - 24.0, hvc.where(lst, lst, lst + 24.0))


class NRLMSISE00:
    """The NRLMSISE-00 density for :class:`~analytical_astro_prop.atmosphere.Drag`, with
    the space weather of ``space_weather`` (default the data directory's CSSI file),
    the Sun of ``ephemeris`` (default DE440), heights on ``ellipsoid``, the switches
    ``sw`` (:func:`switches`), UT1 from ``eop`` (default the data directory's) and the
    local solar time ``lst``: ``"apparent"`` (the Sun's hour angle, Orekit's default)
    or ``"mean"`` (UT plus longitude, the reference driver's).

    In a propagator the space weather, the day of the year and the UT1 time of day
    are segment data, exact: segments also end every 3 hours UTC, where the space
    weather changes, and at UT1 midnight, where the day of the year does. The
    propagation restarts where the height crosses one of :data:`BRANCH_HEIGHTS`."""

    def __init__(self, space_weather: "CssiSpaceWeather | None" = None, ephemeris: "JPLEphemeris | None" = None,
                 ellipsoid: "Ellipsoid | None" = None, sw: Switches | None = None, eop: "EOPTable | None" = None,
                 lst: Literal["apparent", "mean"] = "apparent") -> None:
        from analytical_astro_prop.atmosphere import WGS84
        if lst not in ("apparent", "mean"):
            raise ValueError(f"lst is 'apparent' or 'mean', not {lst!r}")
        self._space_weather = space_weather
        self._ephemeris = ephemeris
        self.ellipsoid = ellipsoid or WGS84
        self.sw = sw or switches()
        self._eop = eop
        self.lst = lst

    @property
    def space_weather(self) -> "CssiSpaceWeather":
        if self._space_weather is None:
            from analytical_astro_prop.spaceweather import cssi
            self._space_weather = cssi()
        return self._space_weather

    @property
    def ephemeris(self) -> "JPLEphemeris":
        if self._ephemeris is None:
            from analytical_astro_prop.ephemerides import de440
            self._ephemeris = de440()
        return self._ephemeris

    @property
    def eop(self) -> "EOPTable":
        if self._eop is None:
            from analytical_astro_prop import eop
            self._eop = eop.iers2010()
        return self._eop

    # -------------------------------------------------------------- time

    def _ut1(self, epoch: Epoch) -> Epoch:
        """UT1 as an Epoch's day and seconds."""
        from analytical_astro_prop.timescales import Epoch
        return Epoch.tai(epoch.day, epoch.sec + self.eop.at(epoch.mjd_utc()).ut1_tai)

    def time_of_day(self, epoch: Epoch) -> tuple[int, float]:
        """``(day of the year, seconds of the day)`` in UT1 at ``epoch``."""
        from analytical_astro_prop.timescales import _civil_from_days, _days_from_civil
        u = self._ut1(epoch)
        y, _, _ = _civil_from_days(u.day)
        return u.day - _days_from_civil(y, 1, 1) + 1, u.sec

    def _ut1_midnight(self, day: int) -> Epoch:
        from analytical_astro_prop.timescales import Epoch
        e = Epoch.tai(day, 0.0)
        for _ in range(4):
            e = Epoch.tai(day, -self.eop.at(e.mjd_utc()).ut1_tai)
        return e

    def ut1_day(self, epoch: Epoch) -> tuple[Epoch, Epoch]:
        """``(start, end)``: the UT1 day holding ``epoch``."""
        day = self._ut1(epoch).day
        return self._ut1_midnight(day), self._ut1_midnight(day + 1)

    # -------------------------------------------------------------- density

    def density_at(self, r: npt.ArrayLike, epoch: Epoch, rotation: FloatArray) -> float:
        """The density (kg/m^3) at ``r`` (km, GCRF) at ``epoch``, with ``M`` the
        GCRF-to-ITRF rotation then. NumPy."""
        rb = [float(c) for c in rotation @ np.asarray(r, float)]
        lat, lon, h = self.ellipsoid.geodetic(rb[0], rb[1], rb[2])
        doy, sec = self.time_of_day(epoch)
        if self.lst == "apparent":
            sun = [float(c) for c in rotation @ self.ephemeris.geocentric("sun", epoch)]
            lst = local_solar_time(rb, sun)
        else:
            lst = mean_solar_time(epoch - self.ut1_day(epoch)[0], math.degrees(lon))
        f107a, f107, *ap = self.space_weather.inputs(epoch)
        return float(density(doy, sec, math.degrees(lat), math.degrees(lon), lst, f107a, f107, ap, h, self.sw))

    def on_graph(self, model: "Model", r: Sequence[Node], rb: Sequence[Node]) -> Value:
        """The density at ``r`` (GCRF) and ``rb`` (ITRF), nodes on ``model``'s graph."""
        from analytical_astro_prop.atmosphere import earth_fixed
        from analytical_astro_prop.spaceweather import CssiSpaceWeather
        g = model.graph
        epoch = model.require_epoch("NRLMSISE-00")
        lat, lon, h = self.ellipsoid.geodetic(rb[0], rb[1], rb[2])
        deg = 180.0 / math.pi

        def cell(t: float) -> tuple[float, float]:
            a, b = CssiSpaceWeather.cell(epoch + t)
            return a - epoch, b - epoch

        def ut1_day(t: float) -> tuple[float, float]:
            a, b = self.ut1_day(epoch + t)
            return a - epoch, b - epoch
        model.add_partition(cell)
        model.add_partition(ut1_day)
        doy, midnight = model.segment_data("_msis_day", 2, lambda a, b: [
            self.time_of_day(epoch + (a + b) / 2)[0], self.ut1_day(epoch + (a + b) / 2)[0] - epoch])
        # UT1 seconds of the day: UT1 - TAI is a cubic over a UTC day, so degree 3 is exact
        (sec,) = model.series("_msis_sec", lambda ts: np.array(
            [self.time_of_day(epoch + float(t))[1] for t in np.atleast_1d(ts)]), 3)
        weather = model.series("_msis_weather", lambda ts: np.array(
            [self.space_weather.inputs(epoch + float(t)) for t in np.atleast_1d(ts)]).T, 1)
        f107a, f107, *ap = (Node(g, i) for i in weather)
        if self.lst == "apparent":
            rotation, _ = earth_fixed(model)
            s = [Node(g, i) for i in self.ephemeris.on_graph(model, "sun")]
            sun = [rotation[i][0] * s[0] + rotation[i][1] * s[1] + rotation[i][2] * s[2] for i in range(2)]
            lst = local_solar_time(rb, sun)
        else:
            lst = mean_solar_time(Node(g, model.t) - Node(g, midnight), lon * deg)
        for height in BRANCH_HEIGHTS:
            model.add_event((h - height).id)
        return density(Node(g, doy), Node(g, sec), lat * deg, lon * deg, lst, f107a, f107, ap, h, self.sw)
