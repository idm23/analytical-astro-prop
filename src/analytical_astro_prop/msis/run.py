"""One evaluation of NRLMSISE-00, from the inputs to the densities."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Node

from analytical_astro_prop.msis import expansions, profiles
from analytical_astro_prop.msis.branches import gt
from analytical_astro_prop.msis.constants import (
    ALPHA,
    ALTL,
    AMU,
    AR_MASS,
    DAY_TO_RAD,
    DEG_TO_RAD,
    FLUX_REF,
    G_REF,
    H_MASS,
    HE_MASS,
    HOUR_TO_RAD,
    LAT_REF,
    N2_MASS,
    N_MASS,
    O2_MASS,
    O_MASS,
    ZMIX,
    ZN1,
    ZN2,
    ZN3,
)
from analytical_astro_prop.msis.lower_coefficients import PAVGM, PDL, PDM, PMA, PTL, PTM
from analytical_astro_prop.msis.profiles import ccor, ccor2, dnet, scalh
from analytical_astro_prop.msis.thermosphere_coefficients import PD, PS, PT
from analytical_astro_prop.types import Value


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
        """The densities, with the total mass density from them.

        Parameters
        ----------
        he : Value
            Helium, m^-3.
        o : Value
            Atomic oxygen, m^-3.
        n2 : Value
            Molecular nitrogen, m^-3.
        o2 : Value
            Molecular oxygen, m^-3.
        ar : Value
            Argon, m^-3.
        h : Value
            Atomic hydrogen, m^-3.
        n : Value
            Atomic nitrogen, m^-3.
        anomalous_o : Value
            Anomalous oxygen, m^-3, which the mass leaves out.

        Returns
        -------
        Densities
            The densities.
        """
        mass = AMU * (HE_MASS * he + O_MASS * o + N2_MASS * n2 + O2_MASS * o2 + AR_MASS * ar + H_MASS * h
                      + N_MASS * n)
        return cls(he, o, n2, o2, ar, h, n, anomalous_o, mass)

    def values(self) -> tuple[Value, ...]:
        """The species' densities in the order of :data:`SPECIES`, then ``mass``.

        Returns
        -------
        tuple[Value, ...]
            The nine values.
        """
        return (self.he, self.o, self.n2, self.o2, self.ar, self.h, self.n, self.anomalous_o, self.mass)


class Run:
    """One evaluation of the model (Orekit's ``NRLMSISE00.Output``) at fixed inputs.

    ``sw`` are the 24 switches and ``swc`` those of the cross terms (:func:`switches`)."""

    def __init__(self, doy: Value, sec: Value, lat: Value, lon: Value, hl: Value, f107a: Value, f107: Value,
                 ap: Sequence[Value], sw: Sequence[float], swc: Sequence[float]) -> None:
        self.doy, self.sec, self.lat, self.lon, self.hl = doy, sec, lat, lon, hl
        self.f107a, self.f107, self.ap = f107a, f107, list(ap)
        self.sw, self.swc = sw, swc
        self.apdf: Value = 0.0
        self.apt: Value = 0.0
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

    globe7 = expansions.globe7
    glob7s = expansions.glob7s
    densu = profiles.densu
    densm = profiles.densm

    # -------------------------------------------------------------- the atmosphere

    def gts7(self, alt: Value) -> Densities:
        """The densities above ``ZN2[0]``, keeping on the run what :meth:`gtd7` needs below it.

        Parameters
        ----------
        alt : Value
            Height, km.

        Returns
        -------
        Densities
            The densities.
        """
        sw = self.sw
        xmm = PDM[2][4]
        tinf = gt(alt, ZN1[0], lambda: PTM[0] * PT[0] * (1.0 + sw[16] * self.globe7(PT)),
                   lambda: PTM[0] * PT[0])
        g0 = gt(alt, ZN1[4], lambda: PTM[3] * PS[0] * (1.0 + sw[19] * self.globe7(PS)),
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
        t1, t2, t3, t4, tgn1 = gt(300.0, alt, below300, lambda: (*tn1[1:], tgn1))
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
        db28, dd = species(PD[2], PDM[2], N2_MASS, ALPHA[2])
        zhf = PDL[1][24] * (1.0 + sw[5] * PDL[0][24] * hvc.sin(DEG_TO_RAD * self.lat)
                            * hvc.cos(DAY_TO_RAD * (self.doy - PT[13])))
        zh28 = PDM[2][2] * zhf
        zhm28 = PDM[2][3] * PDL[1][5]
        b28 = densu(zh28, db28, N2_MASS - xmm, ALPHA[2] - 1.0)
        self.dm28 = densu(alt, b28, xmm, ALPHA[2])
        if sw[15] != 0:
            dd = gt(alt, ALTL[2], lambda dd=dd: dd, lambda dd=dd: dnet(dd, self.dm28, zhm28, xmm, N2_MASS))
        n2 = dd

        # He
        db04, dd = species(PD[0], PDM[0], HE_MASS, ALPHA[0])

        def mixed_he(dd: Value = dd) -> Value:
            b04 = densu(PDM[0][2], db04, HE_MASS - xmm, ALPHA[0] - 1.0)
            dm04 = densu(alt, b04, xmm, 0.0)
            net = dnet(dd, dm04, zhm28, xmm, HE_MASS)
            rl = hvc.log(b28 * PDM[0][1] / b04)
            return net * ccor(alt, rl, PDM[0][5] * PDL[1][1], PDM[0][4] * PDL[1][0])
        if sw[15] != 0:
            dd = gt(alt, ALTL[0], lambda dd=dd: dd, mixed_he)
        he = dd

        # O
        db16, dd = species(PD[1], PDM[1], O_MASS, ALPHA[1])

        def mixed_o(dd: Value = dd) -> Value:
            b16 = densu(PDM[1][2], db16, O_MASS - xmm, ALPHA[1] - 1.0)
            dm16 = densu(alt, b16, xmm, 0.0)
            net = dnet(dd, dm16, zhm28, xmm, O_MASS)
            rl = PDM[1][1] * PDL[1][16] * (1.0 + sw[1] * PDL[0][23] * (self.f107a - FLUX_REF))
            net = net * ccor2(alt, rl, PDM[1][5] * PDL[1][3], PDM[1][4] * PDL[1][2],
                                    PDM[1][5] * PDL[1][4])
            return net * ccor(alt, PDM[1][3] * PDL[1][14], PDM[1][7] * PDL[1][13], PDM[1][6] * PDL[1][12])
        if sw[15] != 0:
            dd = gt(alt, ALTL[1], lambda dd=dd: dd, mixed_o)
        o = dd

        # O2
        db32, dd = species(PD[4], PDM[3], O2_MASS, ALPHA[3])
        if sw[15] != 0:
            def mixed_o2(dd: Value = dd) -> Value:
                b32 = densu(PDM[3][2], db32, O2_MASS - xmm, ALPHA[3] - 1.0)
                dm32 = densu(alt, b32, xmm, 0.0)
                net = dnet(dd, dm32, zhm28, xmm, O2_MASS)
                rl = hvc.log(b28 * PDM[3][1] / b32)
                return net * ccor(alt, rl, PDM[3][5] * PDL[1][7], PDM[3][4] * PDL[1][6])
            dd = gt(alt, ALTL[3], lambda dd=dd: dd, mixed_o2)
            rc32 = PDM[3][3] * PDL[1][23] * (1.0 + sw[1] * PDL[0][23] * (self.f107a - FLUX_REF))
            dd = dd * ccor2(alt, rc32, PDM[3][7] * PDL[1][22], PDM[3][6] * PDL[1][21],
                                  PDM[3][7] * PDL[0][22])
        o2 = dd

        # Ar
        db40, dd = species(PD[5], PDM[4], AR_MASS, ALPHA[4])

        def mixed_ar(dd: Value = dd) -> Value:
            b40 = densu(PDM[4][2], db40, AR_MASS - xmm, ALPHA[4] - 1.0)
            dm40 = densu(alt, b40, xmm, 0.0)
            net = dnet(dd, dm40, zhm28, xmm, AR_MASS)
            rl = hvc.log(b28 * PDM[4][1] / b40)
            return net * ccor(alt, rl, PDM[4][5] * PDL[1][9], PDM[4][4] * PDL[1][8])
        if sw[15] != 0:
            dd = gt(alt, ALTL[4], lambda dd=dd: dd, mixed_ar)
        ar = dd

        # H
        db01, dd = species(PD[6], PDM[5], H_MASS, ALPHA[6])

        def mixed_h(dd: Value = dd) -> Value:
            b01 = densu(PDM[5][2], db01, H_MASS - xmm, ALPHA[6] - 1.0)
            dm01 = densu(alt, b01, xmm, 0.0)
            net = dnet(dd, dm01, zhm28, xmm, H_MASS)
            rl = hvc.log(b28 * PDM[5][1] * math.sqrt(PDL[1][17] * PDL[1][17]) / b01)
            net = net * ccor(alt, rl, PDM[5][5] * PDL[1][11], PDM[5][4] * PDL[1][10])
            return net * ccor(alt, PDM[5][3] * PDL[1][20], PDM[5][7] * PDL[1][19], PDM[5][6] * PDL[1][18])
        if sw[15] != 0:
            dd = gt(alt, ALTL[6], lambda dd=dd: dd, mixed_h)
        h = dd

        # N
        db14, dd = species(PD[7], PDM[6], N_MASS, ALPHA[7])

        def mixed_n(dd: Value = dd) -> Value:
            b14 = densu(PDM[6][2], db14, N_MASS - xmm, ALPHA[7] - 1.0)
            dm14 = densu(alt, b14, xmm, 0.0)
            net = dnet(dd, dm14, zhm28, xmm, N_MASS)
            rl = hvc.log(b28 * PDM[6][1] * PDL[0][2] / b14)
            net = net * ccor(alt, rl, PDM[6][5] * PDL[0][1], PDM[6][4] * PDL[0][0])
            return net * ccor(alt, PDM[6][3] * PDL[0][5], PDM[6][7] * PDL[0][4], PDM[6][6] * PDL[0][3])
        if sw[15] != 0:
            dd = gt(alt, ALTL[7], lambda dd=dd: dd, mixed_n)
        n = dd

        # anomalous O
        g16h = sw[21] * self.globe7(PD[8])
        db16h = PDM[7][0] * hvc.exp(g16h) * PD[8][0]
        tho = PDM[7][9] * PDL[0][6]
        dd = densu(alt, db16h, O_MASS, ALPHA[8], t_inf=tho, t_lb=tho)
        zsht = PDM[7][5]
        zmho = PDM[7][4]
        zsho = scalh(self, zmho, O_MASS, tho)
        anomalous_o = dd * hvc.exp(-zsht / zsho * (hvc.exp((zmho - alt) / zsht) - 1.0))

        cm3 = 1.0e6     # per cm^3 to per m^3
        return Densities.of_species(he * cm3, o * cm3, n2 * cm3, o2 * cm3, ar * cm3, h * cm3, n * cm3,
                                    anomalous_o * cm3)

    def gtd7(self, alt: Value) -> Densities:
        """The densities at any height: :meth:`gts7`, and below ``ZN2[0]`` the lower atmosphere's profiles.

        Parameters
        ----------
        alt : Value
            Height, km.

        Returns
        -------
        Densities
            The densities. The total mass leaves anomalous oxygen out.
        """
        altt = gt(alt, ZN2[0], lambda: alt, lambda: ZN2[0])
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
        dmc = gt(alt, ZMIX, lambda: 1.0 - (ZN2[0] - alt) / (ZN2[0] - ZMIX), lambda: 0.0)
        dz28 = up.n2
        dm28m = self.dm28 * 1.0e6
        dmr = dz28 / dm28m - 1.0
        n2 = self.densm(alt, dm28m, PDM[2][4], tn2, tgn2, tn3, tgn3) * (1.0 + dmr * dmc)

        def mixed(above: Value, k: int) -> Value:
            dmr = above / (dz28 * PDM[k][1]) - 1.0
            return n2 * PDM[k][1] * (1.0 + dmr * dmc)
        return Densities.of_species(he=mixed(up.he, 0), o=0.0, n2=n2, o2=mixed(up.o2, 3), ar=mixed(up.ar, 4),
                                    h=0.0, n=0.0, anomalous_o=0.0)
