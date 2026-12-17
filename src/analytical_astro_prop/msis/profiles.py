"""Temperature and density profiles with height: splines of ``1/T``, diffusive equilibrium and mixing.

:func:`densu` and :func:`densm` are bound as methods of :class:`~analytical_astro_prop.msis.run.Run`.
"""

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Node

from analytical_astro_prop.msis.branches import ge, gt, larger, number, smaller
from analytical_astro_prop.msis.constants import EXP_MAX, R_GAS, ZN1, ZN2, ZN3
from analytical_astro_prop.types import Value

if TYPE_CHECKING:
    from analytical_astro_prop.msis.run import Run

#: A spline of ``1/T``: its nodes, values and second derivatives, the point and the scale.
Profile: TypeAlias = tuple[list[Value], list[Value], list[Value], Value, Value]


def ccor(alt: Value, r: Value, h1: Value, zh: Value) -> Value:
    """The chemistry and dissociation correction.

    Parameters
    ----------
    alt : Value
        Height, km.
    r : Value
        Logarithm of the correction well below ``zh``.
    h1 : Value
        Scale height of the transition, km.
    zh : Value
        Height at the middle of the transition, km.

    Returns
    -------
    Value
        The factor on the density, one far above ``zh``.
    """
    e = (alt - zh) / h1
    return gt(e, 70.0, lambda: 1.0,
               lambda: gt(-70.0, e, lambda: hvc.exp(r), lambda: hvc.exp(r / (1.0 + hvc.exp(e)))))


def ccor2(alt: Value, r: Value, h1: Value, zh: Value, h2: Value) -> Value:
    """The O and O2 chemistry and dissociation correction, with two scale heights.

    Parameters
    ----------
    alt : Value
        Height, km.
    r : Value
        Logarithm of the correction well below ``zh``.
    h1 : Value
        Scale height of the transition, km.
    zh : Value
        Height at the middle of the transition, km.
    h2 : Value
        Second scale height, km.

    Returns
    -------
    Value
        The factor on the density, one far above ``zh``.
    """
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
    return gt(e, 70.0, lambda: 1.0, lambda: gt(-70.0, e, lambda: hvc.exp(r), lambda: mid))


def scalh(run: "Run", alt: Value, xm: Value, temp: Value) -> Value:
    """The scale height of a gas.

    Parameters
    ----------
    run : Run
        The evaluation, whose gravity and temperatures are used.
    alt : Value
        Height, km.
    xm : Value
        Molecular weight; zero asks for the temperature instead.
    temp : Value
        Temperature, K.

    Returns
    -------
    Value
        Scale height, km.
    """
    denom = 1.0 + alt / run.rlat
    return R_GAS * temp / (run.glat / (denom * denom) * xm)


def dnet(dd: Value, dm: Value, zhm: Value, xmm: Value, xm: Value) -> Value:
    """The turbopause correction, which joins the diffusive and the mixed density.

    Parameters
    ----------
    dd : Value
        Diffusive density.
    dm : Value
        Fully mixed density.
    zhm : Value
        Scale height of the transition, km.
    xmm : Value
        Mean molecular weight of the mixed atmosphere.
    xm : Value
        The species' molecular weight.

    Returns
    -------
    Value
        The combined density.
    """
    if not isinstance(dd, Node) and not isinstance(dm, Node) and not (dm > 0 and dd > 0):
        if dd == 0 and dm == 0:
            return 1.0
        if dm == 0:
            return dd
        if dd == 0:
            return dm
    a = zhm / (xmm - xm)
    ylog = a * hvc.log(dm / dd)
    return gt(-10.0, ylog, lambda: dd,
               lambda: gt(ylog, 10.0, lambda: dm, lambda: dd * (1.0 + hvc.exp(ylog)) ** (1.0 / a)))


def galt(run: "Run", alt: Value) -> Value:
    """Gravity at a height.

    Parameters
    ----------
    run : Run
        The evaluation, whose gravity and temperatures are used.
    alt : Value
        Height, km.

    Returns
    -------
    Value
        The acceleration, cm/s^2.
    """
    r = 1.0 + alt / run.rlat
    return run.glat / (r * r)


def zeta(run: "Run", zz: Value, zl: Value) -> Value:
    """Geopotential height above a level.

    Parameters
    ----------
    run : Run
        The evaluation, whose gravity and temperatures are used.
    zz : Value
        Height, km.
    zl : Value
        The level, km.

    Returns
    -------
    Value
        Geopotential height, km.
    """
    return (zz - zl) * (run.rlat + zl) / (run.rlat + zz)


def spline(x: Sequence[Value], y: Sequence[Value], yp1: Value, ypn: Value) -> list[Value]:
    """Second derivatives of the cubic spline through points, with given end slopes.

    Parameters
    ----------
    x : Sequence[Value]
        The nodes, in order.
    y : Sequence[Value]
        Values at the nodes.
    yp1 : Value
        Slope at the first node.
    ypn : Value
        Slope at the last node.

    Returns
    -------
    list[Value]
        One second derivative per node.
    """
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


def splint(xa: Sequence[Value], ya: Sequence[Value], y2a: Sequence[Value], x: Value) -> Value:
    """A cubic spline's value, its end intervals extended.

    Parameters
    ----------
    xa : Sequence[Value]
        The spline's nodes.
    ya : Sequence[Value]
        Values at the nodes.
    y2a : Sequence[Value]
        Second derivatives at the nodes.
    x : Value
        Where to evaluate.

    Returns
    -------
    Value
        The value.
    """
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
            if number(xa[k]) > x:
                hi = k
            else:
                lo = k
        return piece(lo)
    out = piece(0)
    for k in range(1, n - 1):
        out = gt(xa[k], x, lambda o=out: o, lambda k=k: piece(k))
    return out


def splini(xa: Sequence[Value], ya: Sequence[Value], y2a: Sequence[Value], x: Value) -> Value:
    """A cubic spline's integral from its first node.

    Parameters
    ----------
    xa : Sequence[Value]
        The spline's nodes.
    ya : Sequence[Value]
        Values at the nodes.
    y2a : Sequence[Value]
        Second derivatives at the nodes.
    x : Value
        Where to evaluate.

    Returns
    -------
    Value
        The integral up to ``x``.
    """
    n = len(xa)
    yi = 0.0
    for lo in range(n - 1):
        hi = lo + 1

        def term(lo: int = lo, hi: int = hi) -> Value:
            # x up to xa[hi] (the original's x < xa[hi], the same value at the
            # knot), so that at a knot the left interval carries the derivative
            xx = x if hi == n - 1 else ge(xa[hi], x, lambda: x, lambda: xa[hi])
            h = xa[hi] - xa[lo]
            a = (xa[hi] - xx) / h
            b = (xx - xa[lo]) / h
            a2, b2 = a * a, b * b
            return ((1.0 - a2) * ya[lo] / 2.0 + b2 * ya[hi] / 2.0
                    + ((-(1.0 + a2 * a2) / 4.0 + a2 / 2.0) * y2a[lo]
                       + (b2 * b2 / 4.0 - b2 / 2.0) * y2a[hi]) * h * h / 6.0) * h
        if not isinstance(x, Node):
            if not x > number(xa[lo]):
                break
            yi = yi + term()
        else:
            yi = yi + gt(x, xa[lo], term, lambda: 0.0)
    return yi


def profile(run: "Run", zn: Sequence[Value], tn: Sequence[Value], tgn: Sequence[Value], z: Value) -> Profile:
    """The spline of ``1/T`` over temperature nodes, ready to evaluate at a height.

    Parameters
    ----------
    run : Run
        The evaluation, whose gravity and temperatures are used.
    zn : Sequence[Value]
        Heights of the nodes, km.
    tn : Sequence[Value]
        Temperatures at the nodes, K.
    tgn : Sequence[Value]
        Temperature gradients at the two ends.
    z : Value
        Height, km.

    Returns
    -------
    Profile
        The spline's nodes, values and second derivatives, then the point and the length scale.
    """
    mn = len(zn)
    zgdif = zeta(run, zn[mn - 1], zn[0])
    xs = [zeta(run, zn[k], zn[0]) / zgdif for k in range(mn)]
    ys = [1.0 / tn[k] for k in range(mn)]
    q = (run.rlat + zn[mn - 1]) / (run.rlat + zn[0])
    yd1 = -tgn[0] / (tn[0] * tn[0]) * zgdif
    yd2 = -tgn[1] / (tn[mn - 1] * tn[mn - 1]) * zgdif * q * q
    y2 = spline(xs, ys, yd1, yd2)
    x = zeta(run, z, zn[0]) / zgdif
    return xs, ys, y2, x, zgdif


def densu(run: "Run", alt: Value, dlb: Value, tinf: Value, tlb: Value, xm: Value, alpha: Value, zlb: Value,
          s2: Value) -> Value:
    """The density of a species in diffusive equilibrium above ``ZN2[0]``.

    The temperature is the Bates profile above ``ZN1[0]`` and a spline below it.

    Parameters
    ----------
    run : Run
        The evaluation, whose gravity and temperatures are used.
    alt : Value
        Height, km.
    dlb : Value
        Density at the lower boundary.
    tinf : Value
        Exospheric temperature, K.
    tlb : Value
        Temperature at the lower boundary, K.
    xm : Value
        Molecular weight; zero asks for the temperature instead.
    alpha : Value
        Thermal diffusion coefficient.
    zlb : Value
        Height of the lower boundary, km.
    s2 : Value
        Shape of the Bates profile, 1/km.

    Returns
    -------
    Value
        The density, or with ``xm = 0`` the temperature.

    Raises
    ------
    ArithmeticError
        If the density overflows.
    """
    z = larger(alt, ZN1[0])
    zg2 = zeta(run, z, zlb)
    tt = tinf - (tinf - tlb) * hvc.exp(-s2 * zg2)
    ta = tt

    def below() -> tuple[Value, Profile]:
        p = (run.rlat + zlb) / (run.rlat + ZN1[0])
        dta = (tinf - ta) * s2 * p * p
        tn = [ta, *run.meso_tn1[1:]]
        sp = profile(run, ZN1, tn, [dta, run.meso_tgn1[1]], larger(alt, ZN1[-1]))
        return 1.0 / splint(*sp[:4]), sp
    lower = None
    if isinstance(alt, Node) or alt < ZN1[0]:
        lower = below()
    tz = tt if lower is None else gt(ZN1[0], alt, lambda: lower[0], lambda: tt)
    if xm == 0:
        return tz
    glb = galt(run, zlb)
    gamma = xm * glb / (R_GAS * s2 * tinf)
    e = hvc.exp(-s2 * gamma * zg2)
    if isinstance(e, Node):
        expl = smaller(EXP_MAX, e)
        dens = dlb * expl * (tlb / tt) ** (1.0 + alpha + gamma)
    else:
        expl = EXP_MAX if number(tt) <= 0 else min(EXP_MAX, e)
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
        gamma2 = xm * galt(run, ZN1[0]) * zgdif / R_GAS
        yi = splini(xs, ys, y2, x)
        if isinstance(yi, Node) or isinstance(tzl, Node):
            expl2 = smaller(EXP_MAX, gamma2 * yi)
        else:
            expl2 = EXP_MAX if tzl <= 0 else min(EXP_MAX, number(gamma2 * yi))
        return dens * (ta / tzl) ** (1.0 + alpha) * hvc.exp(-expl2)
    return gt(ZN1[0], alt, corrected, lambda: dens)


def densm(run: "Run", alt: Value, d0: Value, xm: Value, tn2: Sequence[Value], tgn2: Sequence[Value],
          tn3: Sequence[Value], tgn3: Sequence[Value]) -> Value:
    """The density below ``ZN2[0]``, over temperature splines.

    The splines' nodes are ``ZN2``, and below ``ZN3[0]`` ``ZN3``.

    Parameters
    ----------
    run : Run
        The evaluation, whose gravity and temperatures are used.
    alt : Value
        Height, km.
    d0 : Value
        Density at ``ZN2[0]``.
    xm : Value
        Molecular weight; zero asks for the temperature instead.
    tn2 : Sequence[Value]
        Temperatures at ``ZN2``, K.
    tgn2 : Sequence[Value]
        Temperature gradients at the ends of ``ZN2``.
    tn3 : Sequence[Value]
        Temperatures at ``ZN3``, K.
    tgn3 : Sequence[Value]
        Temperature gradients at the ends of ``ZN3``.

    Returns
    -------
    Value
        The density, or with ``xm = 0`` the temperature.
    """
    dens = d0
    z = larger(alt, ZN2[-1])
    xs, ys, y2, x, zgdif = profile(run, ZN2, tn2, tgn2, z)
    tz = 1.0 / splint(xs, ys, y2, x)
    if xm != 0.0:
        gamm = xm * galt(run, ZN2[0]) * zgdif / R_GAS
        expl = smaller(EXP_MAX, gamm * splini(xs, ys, y2, x))
        dens = dens * (tn2[0] / tz) * hvc.exp(-expl)

    def stratosphere() -> Value:
        xs, ys, y2, x, zgdif = profile(run, ZN3, tn3, tgn3, alt)
        tz3 = 1.0 / splint(xs, ys, y2, x)
        if xm == 0.0:
            return tz3
        gamm = xm * galt(run, ZN3[0]) * zgdif / R_GAS
        expl = smaller(EXP_MAX, gamm * splini(xs, ys, y2, x))
        return dens * (tn3[0] / tz3) * hvc.exp(-expl)
    return gt(alt, ZN3[0], lambda: tz if xm == 0.0 else dens, stratosphere)
