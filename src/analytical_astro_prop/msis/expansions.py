"""The variations of NRLMSISE-00's quantities with latitude, season, time, flux and Ap.

:func:`globe7` and :func:`glob7s` are bound as methods of :class:`~analytical_astro_prop.msis.run.Run`.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import hybrid_variational_compiler as hvc

from analytical_astro_prop.msis.branches import smaller
from analytical_astro_prop.msis.constants import DAY_TO_RAD, DEG_TO_RAD, FLUX_REF, HOUR_TO_RAD, LAT_REF, SEC_TO_RAD
from analytical_astro_prop.types import Value

if TYPE_CHECKING:
    from analytical_astro_prop.msis.run import Run


def globe7(run: "Run", p: Sequence[float]) -> Value:
    """The variations of a quantity (the original's ``G(L)``).

    A sum of terms in latitude, the day of the year, local time, flux, Ap, longitude and UT.
    Sets ``run.apdf`` or ``run.apt``, which :func:`glob7s` reads.

    Parameters
    ----------
    run : Run
        The evaluation, whose inputs and Legendre functions are used.
    p : Sequence[float]
        The quantity's coefficients.

    Returns
    -------
    Value
        The variation.
    """
    sw, swc, plg = run.sw, run.swc, run.plg
    doy = run.doy
    t: list[Value] = [0.0] * 14
    cd32 = hvc.cos(DAY_TO_RAD * (doy - p[31]))
    cd18 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[17]))
    cd14 = hvc.cos(DAY_TO_RAD * (doy - p[13]))
    cd39 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[38]))
    df = run.f107 - run.f107a
    dfa = run.f107a - FLUX_REF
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
        t[6] = f2 * ((p[3] * plg[1][1] + p[4] * plg[1][3] + p[27] * plg[1][5] + t71) * run.ctloc
                     + (p[6] * plg[1][1] + p[7] * plg[1][3] + p[28] * plg[1][5] + t72) * run.stloc)
    if sw[8] != 0:
        t81 = (p[23] * plg[2][3] + p[35] * plg[2][5]) * cd14 * swc[5]
        t82 = (p[33] * plg[2][3] + p[36] * plg[2][5]) * cd14 * swc[5]
        t[7] = f2 * ((p[5] * plg[2][2] + p[41] * plg[2][4] + t81) * run.c2tloc
                     + (p[8] * plg[2][2] + p[42] * plg[2][4] + t82) * run.s2tloc)
    if sw[14] != 0:
        t[13] = f2 * ((p[39] * plg[3][3] + (p[93] * plg[3][4] + p[46] * plg[3][6]) * cd14 * swc[5])
                      * run.s3tloc
                      + (p[40] * plg[3][3] + (p[94] * plg[3][4] + p[48] * plg[3][6]) * cd14 * swc[5])
                      * run.c3tloc)
    if sw[9] == -1:
        if p[51] != 0:
            exp1 = hvc.exp(-10800.0 * abs(p[51]) / (1.0 + p[138] * (LAT_REF - abs(run.lat))))
            p24 = max(p[24], 1.0e-4)
            run.apt = sg0(run, smaller(exp1, 0.99999), p24, p[25])
            t[8] = run.apt * (p[50] + p[96] * plg[0][2] + p[54] * plg[0][4]
                               + (p[125] * plg[0][1] + p[126] * plg[0][3] + p[127] * plg[0][5]) * cd14 * swc[5]
                               + (p[128] * plg[1][1] + p[129] * plg[1][3] + p[130] * plg[1][5]) * swc[7]
                               * hvc.cos(HOUR_TO_RAD * (run.hl - p[131])))
    else:
        apd = run.ap[0] - 4.0
        p44 = 1.0e-5 if p[43] < 0.0 else p[43]
        p45 = p[44]
        run.apdf = apd + (p45 - 1.0) * (apd + (hvc.exp(-p44 * apd) - 1.0) / p44)
        if sw[9] != 0:
            t[8] = run.apdf * (p[32] + p[45] * plg[0][2] + p[34] * plg[0][4]
                                + (p[100] * plg[0][1] + p[101] * plg[0][3] + p[102] * plg[0][5]) * cd14 * swc[5]
                                + (p[121] * plg[1][1] + p[122] * plg[1][3] + p[123] * plg[1][5]) * swc[7]
                                * hvc.cos(HOUR_TO_RAD * (run.hl - p[124])))
    if sw[10] != 0:
        lonr = DEG_TO_RAD * run.lon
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
                     * hvc.cos(SEC_TO_RAD * (run.sec - p[71])))
            t[11] = t[11] + swc[11] * (1.0 + p[137] * dfa * swc[1]) * (
                p[76] * plg[2][3] + p[77] * plg[2][5] + p[78] * plg[2][7]) * hvc.cos(
                SEC_TO_RAD * (run.sec - p[79]) + 2.0 * lonr)
        if sw[13] != 0:
            if sw[9] == -1:
                if p[51] != 0.0:
                    apt = run.apt
                    t[12] = (apt * swc[11] * (1.0 + p[132] * plg[0][1])
                             * (p[52] * plg[1][2] + p[98] * plg[1][4] + p[67] * plg[1][6])
                             * hvc.cos(DEG_TO_RAD * (run.lon - p[97]))
                             + apt * swc[11] * swc[5] * cd14
                             * (p[133] * plg[1][1] + p[134] * plg[1][3] + p[135] * plg[1][5])
                             * hvc.cos(DEG_TO_RAD * (run.lon - p[136]))
                             + apt * swc[12]
                             * (p[55] * plg[0][1] + p[56] * plg[0][3] + p[57] * plg[0][5])
                             * hvc.cos(SEC_TO_RAD * (run.sec - p[58])))
            else:
                apdf = run.apdf
                t[12] = (apdf * swc[11] * (1.0 + p[120] * plg[0][1])
                         * ((p[60] * plg[1][2] + p[61] * plg[1][4] + p[62] * plg[1][6])
                            * hvc.cos(DEG_TO_RAD * (run.lon - p[63])))
                         + apdf * swc[11] * swc[5] * cd14
                         * (p[115] * plg[1][1] + p[116] * plg[1][3] + p[117] * plg[1][5])
                         * hvc.cos(DEG_TO_RAD * (run.lon - p[118]))
                         + apdf * swc[12]
                         * (p[83] * plg[0][1] + p[84] * plg[0][3] + p[85] * plg[0][5])
                         * hvc.cos(SEC_TO_RAD * (run.sec - p[75])))
    tinf = p[30]
    for i in range(14):
        if sw[i + 1] != 0:
            tinf = tinf + abs(sw[i + 1]) * t[i]
    return tinf


def glob7s(run: "Run", p: Sequence[float]) -> Value:
    """The variations of the lower atmosphere's quantities, a shorter ``G(L)``.

    Parameters
    ----------
    run : Run
        The evaluation, whose inputs and Legendre functions are used.
    p : Sequence[float]
        The quantity's coefficients.

    Returns
    -------
    Value
        The variation.
    """
    sw, swc, plg = run.sw, run.swc, run.plg
    doy = run.doy
    t: list[Value] = [0.0] * 14
    cd32 = hvc.cos(DAY_TO_RAD * (doy - p[31]))
    cd18 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[17]))
    cd14 = hvc.cos(DAY_TO_RAD * (doy - p[13]))
    cd39 = hvc.cos(2.0 * DAY_TO_RAD * (doy - p[38]))
    t[0] = p[21] * (run.f107a - FLUX_REF)
    t[1] = (p[1] * plg[0][2] + p[2] * plg[0][4] + p[22] * plg[0][6]
            + p[26] * plg[0][1] + p[14] * plg[0][3] + p[59] * plg[0][5])
    t[2] = (p[18] + p[47] * plg[0][2] + p[29] * plg[0][4]) * cd32
    t[3] = (p[15] + p[16] * plg[0][2] + p[30] * plg[0][4]) * cd18
    t[4] = (p[9] * plg[0][1] + p[10] * plg[0][3] + p[20] * plg[0][5]) * cd14
    t[5] = (p[37] * plg[0][1]) * cd39
    if sw[7] != 0:
        t71 = p[11] * plg[1][2] * cd14 * swc[5]
        t72 = p[12] * plg[1][2] * cd14 * swc[5]
        t[6] = ((p[3] * plg[1][1] + p[4] * plg[1][3] + t71) * run.ctloc
                + (p[6] * plg[1][1] + p[7] * plg[1][3] + t72) * run.stloc)
    if sw[8] != 0:
        t81 = (p[23] * plg[2][3] + p[35] * plg[2][5]) * cd14 * swc[5]
        t82 = (p[33] * plg[2][3] + p[36] * plg[2][5]) * cd14 * swc[5]
        t[7] = ((p[5] * plg[2][2] + p[41] * plg[2][4] + t81) * run.c2tloc
                + (p[8] * plg[2][2] + p[42] * plg[2][4] + t82) * run.s2tloc)
    if sw[14] != 0:
        t[13] = p[39] * plg[3][3] * run.s3tloc + p[40] * plg[3][3] * run.c3tloc
    if sw[9] == 1:
        t[8] = run.apdf * (p[32] + p[45] * plg[0][2] * swc[2])
    elif sw[9] == -1:
        t[8] = run.apt * (p[50] + p[96] * plg[0][2] * swc[2])
    if not (sw[10] == 0 or sw[11] == 0):
        lonr = DEG_TO_RAD * run.lon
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


def sg0(run: "Run", ex: Value, p24: Value, p25: Value) -> Value:
    """The Ap term's weighting of the past Ap values (switch 9 = -1).

    Parameters
    ----------
    run : Run
        The evaluation, whose inputs and Legendre functions are used.
    ex : Value
        Decay of an Ap value's weight over three hours.
    p24 : Value
        The quantity's coefficient 24.
    p25 : Value
        The quantity's coefficient 25.

    Returns
    -------
    Value
        The weighted Ap term.
    """
    g = [g0(run.ap[i], p24, p25) for i in range(1, 7)]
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


def g0(ap: Value, p24: Value, p25: Value) -> Value:
    """One Ap value's contribution to the Ap term.

    Parameters
    ----------
    ap : Value
        The Ap value.
    p24 : Value
        The quantity's coefficient 24.
    p25 : Value
        The quantity's coefficient 25.

    Returns
    -------
    Value
        The contribution.
    """
    am4 = ap - 4.0
    return am4 + (p25 - 1.0) * (am4 + (hvc.exp(-p24 * am4) - 1.0) / p24)
