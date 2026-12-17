"""Averaged propagation in mean elements: Kepler's equation on the graph, the classical
first-order secular rates of J2 (Kozai 1959; Vallado 2013 sec. 9.6), and a day of
averaged flight against the windowed mean of the osculating flight, under drag and a
force that turns with the Earth."""

import math
from collections.abc import Mapping

import hybrid_variational_compiler as hvc
import numpy as np
import pytest
import sympy as sp

from analytical_astro_prop import EARTH, Gravity
from analytical_astro_prop.elements import cartesian_to_equinoctial, keplerian_to_cartesian
from analytical_astro_prop.forces import SympyForce
from analytical_astro_prop.kepler import ECCENTRIC_ANOMALY, ECCENTRIC_LONGITUDE, mean_from_true, true_from_mean
from analytical_astro_prop.propagation import MEAN_COORDINATES, Force, Propagator
from analytical_astro_prop.types import FloatArray

ORBIT = (7000.0, 0.04, np.radians(53.0), 0.7, 2.1, 0.4)        # a, e, i, raan, argp, M


def test_keplers_equation_and_its_derivatives() -> None:
    """The Kepler externs solve their equations and differentiate exactly."""
    g = hvc.Graph()
    lam, f, gg, mean_anom, e = g.vars("lam f g M e")
    ecc_lon = ECCENTRIC_LONGITUDE(lam, f, gg)
    ecc_anom = ECCENTRIC_ANOMALY(mean_anom, e)
    vals = {"lam": 2.3, "f": 0.05, "g": -0.08, "M": 0.9, "e": 0.3}
    ecc_lon_v, ecc_anom_v = g.evaluate([ecc_lon.id, ecc_anom.id], vals)
    assert ecc_lon_v - 0.05 * math.sin(ecc_lon_v) - 0.08 * math.cos(ecc_lon_v) == pytest.approx(2.3, abs=1e-15)
    assert ecc_anom_v - 0.3 * math.sin(ecc_anom_v) == pytest.approx(0.9, abs=1e-15)
    h = 1e-6
    for out, names in ((ecc_lon, ["lam", "f", "g"]), (ecc_anom, ["M", "e"])):
        grad = g.evaluate(g.gradient(out.id, names), vals)
        second = g.evaluate([g.diff(g.diff(out.id, n), n) for n in names], vals)
        for j, n in enumerate(names):
            up, down = dict(vals), dict(vals)
            up[n] += h
            down[n] -= h
            fu, fd = g.evaluate([out.id], up)[0], g.evaluate([out.id], down)[0]
            assert grad[j] == pytest.approx((fu - fd) / (2 * h), rel=1e-8)
            h2 = 1e-4
            up[n], down[n] = vals[n] + h2, vals[n] - h2
            fu, fd = g.evaluate([out.id], up)[0], g.evaluate([out.id], down)[0]
            assert second[j] == pytest.approx((fu - 2 * g.evaluate([out.id], vals)[0] + fd) / h2 ** 2, rel=1e-5,
                                              abs=1e-7)


def test_mean_and_true_angles_round_trip() -> None:
    """Converting the true angle to the mean one and back changes nothing."""
    rng = np.random.default_rng(5)
    for coordinates in ("equinoctial", "keplerian"):
        for _ in range(10):
            x = (np.array([7000.0, 0.1, -0.05, 0.3, 0.2, rng.uniform(-np.pi, np.pi)]) if coordinates == "equinoctial"
                 else np.array([7000.0, rng.uniform(0, 0.6), 0.9, 1.0, 2.0, rng.uniform(-np.pi, np.pi)]))
            y = true_from_mean(coordinates, mean_from_true(coordinates, x))
            assert np.angle(np.exp(1j * (y[5] - x[5]))) == pytest.approx(0.0, abs=1e-13)


def _secular(a: float, e: float, i: float, mu: float = EARTH.mu, radius: float = EARTH.radius,
             j2: float = EARTH.J[2]) -> tuple[float, float, float, float]:
    """First-order secular rates of J2: raan, argp and M (beyond n)."""
    n = math.sqrt(mu / a ** 3)
    k = n * j2 * (radius / (a * (1 - e * e))) ** 2
    return (-1.5 * k * math.cos(i), 0.75 * k * (5 * math.cos(i) ** 2 - 1),
            0.75 * k * math.sqrt(1 - e * e) * (3 * math.cos(i) ** 2 - 1), n)


@pytest.fixture(scope="module")
def j2_mean() -> dict[str, Propagator]:
    """Averaged propagators under J2, one per set of elements."""
    return {c: Propagator([Gravity.of(EARTH, degree=2)], name=f"test_avg_j2_{c}", coordinates=c, averaged=True)
            for c in MEAN_COORDINATES}


def test_j2_secular_rates(j2_mean: Mapping[str, Propagator]) -> None:
    """Averaged rates under J2 are the textbook secular rates."""
    a, e, i, raan, argp, mean_anom = ORBIT
    draan, dargp, dmean, n = _secular(a, e, i)
    kep = j2_mean["keplerian"].rates(0.0, np.array(ORBIT))
    assert kep[:3] == pytest.approx(np.zeros(3), abs=1e-16)
    assert kep[3:] == pytest.approx([draan, dargp, n + dmean], rel=1e-11)
    # the same in equinoctial elements: (f, g) turns at argp' + raan', (h, k) at raan'
    p = a * (1 - e * e)
    f, g = e * math.cos(argp + raan), e * math.sin(argp + raan)
    h, k = math.tan(i / 2) * math.cos(raan), math.tan(i / 2) * math.sin(raan)
    lam = mean_anom + argp + raan
    eq = j2_mean["equinoctial"].rates(0.0, np.array([p, f, g, h, k, lam]))
    w = dargp + draan
    assert eq == pytest.approx([0.0, -g * w, f * w, -k * draan, h * draan, n + dmean + w], rel=1e-11, abs=1e-16)


def _forces() -> list[Force]:
    """J2, drag in an exponential atmosphere turning with the Earth, and a small force
    fixed in the Earth (a crude tesseral term): every force's time and place matter."""
    omega = 7.292115e-5

    def drag(t: sp.Symbol, r: sp.Matrix, v: sp.Matrix) -> sp.Matrix:
        x, y, z = r.flat()
        rn = sp.sqrt(x ** 2 + y ** 2 + z ** 2)
        rho = 2e-12 * sp.exp(-(rn - 6778.0) / 60.0) * 1e9          # kg/km^3
        vr = sp.Matrix(v) - sp.Matrix([-omega * y, omega * x, 0])
        speed = sp.sqrt(sp.Add(*(c ** 2 for c in vr.flat())))
        return -0.5 * 2.2 * 0.01e-6 * rho * speed * vr               # B = Cd A/m, A/m in km^2/kg

    def fixed(t: sp.Symbol, r: sp.Matrix, v: sp.Matrix) -> sp.Matrix:
        th = omega * t
        return 2e-10 * sp.Matrix([sp.cos(th), sp.sin(th), 0.4])
    return [Gravity.of(EARTH, degree=2), SympyForce(drag), SympyForce(fixed)]


def _window_mean(prop: Propagator, x: FloatArray, t: float, period: float, samples: int = 128) -> FloatArray:
    """The mean of the osculating elements (p, f, g, h, k) over the revolution centred on
    ``t``, from the osculating equinoctial state ``x`` at ``t``."""
    ts = t + period * (np.arange(samples) + 0.5) / samples - period / 2
    out = []
    for tk in ts:
        out.append(prop.integrate(t, x, tk, rtol=1e-12, atol=1e-12)[:5])
    return np.mean(out, axis=0)


def test_a_day_averaged_against_the_osculating_flight() -> None:
    """A day of averaged flight follows the mean of the osculating one."""
    osc = Propagator(_forces(), name="test_avg_osc", coordinates="equinoctial")
    avg = Propagator(_forces(), name="test_avg_mean", coordinates="equinoctial", averaged=True)
    r0, v0 = keplerian_to_cartesian((6778.0, 0.002, np.radians(53.0), 0.3, 1.0, 0.0), EARTH.mu)
    x0 = cartesian_to_equinoctial(r0, v0, EARTH.mu)
    period = 2 * math.pi * math.sqrt(6778.0 ** 3 / EARTH.mu)
    duration = 86400.0
    x_end = osc.integrate(0.0, x0, duration, rtol=1e-12, atol=1e-12)
    start, end = _window_mean(osc, x0, 0.0, period), _window_mean(osc, x_end, duration, period)
    # the mean state at 0: the slow elements' window means, and the mean longitude's
    lam0 = mean_from_true("equinoctial", x0)[5]
    mean0 = np.array([*start, lam0])
    mean_end = avg.integrate(0.0, mean0, duration, rtol=1e-12, atol=1e-12)
    drift_osc, drift_avg = end - start, mean_end[:5] - start
    # first order: what is left is second order, J2 squared and drag's response to J2's
    # short-period swing in altitude (60 km scale height, ~10 km swing): about 1%
    assert drift_osc[0] < -0.1                                  # drag lowers p by 180 m
    assert drift_avg[0] == pytest.approx(drift_osc[0], rel=0.02)
    assert drift_avg[1:3] == pytest.approx(drift_osc[1:3], abs=2e-6)
    # J2 turns the node by 5 degrees a day: J2 squared leaves ~5e-5 in (h, k)
    assert drift_avg[3:5] == pytest.approx(drift_osc[3:5], abs=6e-5)
