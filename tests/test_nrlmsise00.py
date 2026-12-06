"""NRLMSISE-00 against the reference cases of the NRL release (as in the C port's and
Orekit's tests), and its graph against its numbers."""

from typing import TypedDict

import hybrid_variational_compiler as hvc
import pytest

from analytical_astro_prop import nrlmsise00 as msis
from analytical_astro_prop.types import Value, number


class _Inputs(TypedDict):
    """doy, sec, alt (km), lat, lon (deg), lst (h), f107a, f107, ap, switch 9."""
    doy: float
    sec: float
    alt: float
    lat: float
    lon: float
    lst: float
    f107a: float
    f107: float
    ap: tuple[float, ...]
    sw9: int


class _Case(TypedDict, total=False):
    """Changes to the base inputs."""
    doy: float
    sec: float
    alt: float
    lat: float
    lon: float
    lst: float
    f107a: float
    f107: float
    ap: tuple[float, ...]
    sw9: int


_BASE: _Inputs = {"doy": 172, "sec": 29000.0, "alt": 400.0, "lat": 60.0, "lon": -70.0, "lst": 16.0, "f107a": 150.0,
                  "f107": 150.0, "ap": (4.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0), "sw9": 1}
CASES: list[_Case] = [{}, {"doy": 81}, {"sec": 75000.0, "alt": 1000.0}, {"alt": 100.0}, {"lat": 0.0}, {"lon": 0.0},
         {"lst": 4.0}, {"f107a": 70.0}, {"f107": 180.0}, {"ap": (40.0, *_BASE["ap"][1:])}, {"alt": 0.0},
         {"alt": 10.0}, {"alt": 30.0}, {"alt": 50.0}, {"alt": 70.0}, {"sw9": -1},
         {"sw9": -1, "alt": 100.0}]

# number densities (cm^-3) and the total mass density (g/cm^3, without anomalous O)
REFERENCE = {
    "He": (
    6.665177E+05, 3.407293E+06, 1.123767E+05, 5.411554E+07, 1.851122E+06, 8.673095E+05,
    5.776251E+05, 3.740304E+05, 6.748339E+05, 5.528601E+05, 1.375488E+14, 4.427443E+13,
    2.127829E+12, 1.412184E+11, 1.254884E+10, 5.196477E+05, 4.260860E+07),
    "O": (
    1.138806E+08, 1.586333E+08, 6.934130E+04, 1.918893E+11, 1.476555E+08, 1.278862E+08,
    6.979139E+07, 4.782720E+07, 1.245315E+08, 1.198041E+08, 0.000000E+00, 0.000000E+00,
    0.000000E+00, 0.000000E+00, 0.000000E+00, 1.274494E+08, 1.241342E+11),
    "N2": (
    1.998211E+07, 1.391117E+07, 4.247105E+01, 6.115826E+12, 1.579356E+07, 1.822577E+07,
    1.236814E+07, 5.240380E+06, 2.369010E+07, 3.495798E+07, 2.049687E+19, 6.597567E+18,
    3.170791E+17, 2.104370E+16, 1.874533E+15, 4.850450E+07, 4.929562E+12),
    "O2": (
    4.022764E+05, 3.262560E+05, 1.322750E-01, 1.225201E+12, 2.633795E+05, 2.922214E+05,
    2.492868E+05, 1.759875E+05, 4.911583E+05, 9.339618E+05, 5.498695E+18, 1.769929E+18,
    8.506280E+16, 5.645392E+15, 4.923051E+14, 1.720838E+06, 1.048407E+12),
    "Ar": (
    3.557465E+03, 1.559618E+03, 2.618848E-05, 6.023212E+10, 1.588781E+03, 2.402962E+03,
    1.405739E+03, 5.501649E+02, 4.578781E+03, 1.096255E+04, 2.451733E+17, 7.891680E+16,
    3.792741E+15, 2.517142E+14, 2.239685E+13, 2.354487E+04, 4.993465E+10),
    "H": (
    3.475312E+04, 4.854208E+04, 2.016750E+04, 1.059880E+07, 5.816167E+04, 3.686389E+04,
    5.291986E+04, 8.896776E+04, 3.244595E+04, 2.686428E+04, 0.000000E+00, 0.000000E+00,
    0.000000E+00, 0.000000E+00, 0.000000E+00, 2.500078E+04, 8.831229E+06),
    "N": (
    4.095913E+06, 4.380967E+06, 5.741256E+03, 2.615737E+05, 5.478984E+06, 3.897276E+06,
    1.069814E+06, 1.979741E+06, 5.370833E+06, 4.889974E+06, 0.000000E+00, 0.000000E+00,
    0.000000E+00, 0.000000E+00, 0.000000E+00, 6.279210E+06, 2.252516E+05),
    "anomalous O": (
    2.667273E+04, 6.956682E+03, 2.374394E+04, 2.819879E-42, 1.264446E+03, 2.667273E+04,
    2.667273E+04, 9.121815E+03, 2.667273E+04, 2.805445E+04, 0.000000E+00, 0.000000E+00,
    0.000000E+00, 0.000000E+00, 0.000000E+00, 2.667273E+04, 2.415246E-42),
    "mass": (
    4.074714E-15, 5.001846E-15, 2.756772E-18, 3.584426E-10, 4.809630E-15, 4.355866E-15,
    2.470651E-15, 1.571889E-15, 4.564420E-15, 4.974543E-15, 1.261066E-03, 4.059139E-04,
    1.950822E-05, 1.294709E-06, 1.147668E-07, 5.881940E-15, 2.914304E-10),
}


def _inputs(case: _Case) -> tuple[_Inputs, msis.Switches]:
    c = _BASE.copy()
    c.update(case)
    return c, msis.switches({9: c["sw9"]})


def _model(c: _Inputs, sw: msis.Switches, alt: float | None = None) -> dict[str, Value]:
    return msis.model(c["doy"], c["sec"], c["lat"], c["lon"], c["lst"], c["f107a"], c["f107"], c["ap"],
                      c["alt"] if alt is None else alt, sw)


@pytest.mark.parametrize("k", range(len(CASES)))
def test_the_reference_cases(k: int) -> None:
    c, sw = _inputs(CASES[k])
    d = _model(c, sw)
    for name, ref in REFERENCE.items():
        value = d[name] * (1e-3 if name == "mass" else 1e-6)
        assert value == pytest.approx(ref[k], rel=5e-7, abs=1e-300), name


@pytest.mark.parametrize("k", [0, 2, 3, 13, 15, 16])
@pytest.mark.parametrize("dh", [-30.0, 0.0, 7.0])
def test_the_graph_is_the_model(k: int, dh: float) -> None:
    """Recorded on a graph with the height and the position's angles as inputs, the
    model evaluates to the numbers', and its derivatives match differences."""
    c, sw = _inputs(CASES[k])
    alt0 = max(c["alt"] + dh, 0.5)
    g = hvc.Graph()
    names = ("alt", "lat", "lon", "lst", "sec")
    x = {n: hvc.Node(g, g.input(n)) for n in names}
    rho = msis.density(c["doy"], x["sec"], x["lat"], x["lon"], x["lst"], c["f107a"], c["f107"], c["ap"],
                       x["alt"], sw)
    assert isinstance(rho, hvc.Node)
    vals = {"alt": alt0, "lat": c["lat"], "lon": c["lon"], "lst": c["lst"], "sec": c["sec"]}
    ref = number(msis.density(c["doy"], c["sec"], c["lat"], c["lon"], c["lst"], c["f107a"], c["f107"], c["ap"],
                              alt0, sw))
    got = g.evaluate([rho.id], vals)[0]
    assert got == pytest.approx(ref, rel=1e-14)
    grad = g.evaluate(g.gradient(rho.id, list(names)), vals)
    for n, dn in zip(names, grad, strict=True):
        h = {"alt": 1e-3, "lat": 1e-4, "lon": 1e-4, "lst": 1e-5, "sec": 1e-1}[n]

        def f(v: float, n: str = n) -> float:
            w = {**vals, n: v}
            return number(msis.density(c["doy"], w["sec"], w["lat"], w["lon"], w["lst"], c["f107a"], c["f107"],
                                       c["ap"], w["alt"], sw))
        fd = (f(vals[n] + h) - f(vals[n] - h)) / (2 * h)
        assert abs(dn - fd) <= 1e-6 * abs(fd) + 1e-9 * abs(ref), n
