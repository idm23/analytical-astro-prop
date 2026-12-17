"""The rates of orbital elements under a perturbing acceleration, recorded on a graph.

:func:`gauss_rates` are Gauss's variational equations; :func:`averaged_rates` their mean over a
revolution. :mod:`analytical_astro_prop.propagation` explains both.
"""

import math
from collections.abc import Sequence

import hybrid_variational_compiler as hvc
import sympy as sp

from analytical_astro_prop.dynamics import gauss_equinoctial, gauss_keplerian
from analytical_astro_prop.elements import (
    equinoctial_frame,
    perifocal_axes,
    symbolic_equinoctial_to_cartesian,
    symbolic_keplerian_to_cartesian,
)
from analytical_astro_prop.kepler import (
    ECCENTRIC_ANOMALY,
    ECCENTRIC_LONGITUDE,
    Coordinates,
    mean_anomaly,
    mean_longitude,
    true_anomaly,
    true_longitude,
)
from analytical_astro_prop.model import STATES, Model
from analytical_astro_prop.types import Scalar

_AVERAGE = "_average_s"            # the input the averages bind: the offset in mean angle


def orbit(coordinates: Coordinates, elements: Sequence[Scalar],
           mu: Scalar) -> tuple[sp.Matrix, sp.Matrix, tuple[sp.Matrix, sp.Matrix, sp.Matrix]]:
    """The orbit with given elements, in SymPy.

    Parameters
    ----------
    coordinates : Coordinates
        Which elements the states are.
    elements : Sequence[Scalar]
        The elements, the true angle last.
    mu : Scalar
        Gravitational parameter of the central body, km^3/s^2.

    Returns
    -------
    tuple[sp.Matrix, sp.Matrix, tuple[sp.Matrix, sp.Matrix, sp.Matrix]]
        Position, velocity and the radial, transverse and normal unit vectors.
    """
    if coordinates == "equinoctial":
        p, f, g, h, k, lon = elements
        pos, vel = symbolic_equinoctial_to_cartesian(p, f, g, h, k, lon, mu)
        fh, gh, wh = equinoctial_frame(h, k)
        return pos, vel, (sp.Matrix(sp.cos(lon) * fh + sp.sin(lon) * gh),
                          sp.Matrix(-sp.sin(lon) * fh + sp.cos(lon) * gh), wh)
    a, e, i, raan, argp, nu = elements
    pos, vel = symbolic_keplerian_to_cartesian(a, e, i, raan, argp, nu, mu)
    p_hat, q_hat, w_hat = perifocal_axes(i, raan, argp)
    return pos, vel, (sp.Matrix(sp.cos(nu) * p_hat + sp.sin(nu) * q_hat),
                      sp.Matrix(-sp.sin(nu) * p_hat + sp.cos(nu) * q_hat), w_hat)


def _guard_step(event: hvc.Event) -> int:
    """A model event's guard: a step id (as :meth:`Model.add_event` records it)."""
    if not isinstance(event.guard, int):
        raise TypeError(f"the guard of {event.name!r} is not a step id")
    return event.guard


def gauss_rates(model: Model, coordinates: Coordinates, states: Sequence[str], accel: Sequence[int],
                mu: float) -> tuple[list[int], list[hvc.Event]]:
    """The elements' rates by Gauss's equations, and the model's events in the elements.

    The perturbing acceleration is evaluated at the elements' position and velocity and
    projected on the radial / transverse / normal frame.

    Parameters
    ----------
    model : Model
        The propagator's model, with the forces recorded on it.
    coordinates : Coordinates
        Which elements the states are.
    states : Sequence[str]
        The elements' names.
    accel : Sequence[int]
        The perturbing acceleration's components, as steps.
    mu : float
        Gravitational parameter of the central body, km^3/s^2.

    Returns
    -------
    tuple[list[int], list[hvc.Event]]
        One rate per element, and the events.
    """
    g, m = model.graph, model
    el = sp.symbols(states, real=True)
    pos, vel, basis = orbit(coordinates, el, mu)
    steps = {s: g.from_sympy(e) for s, e in zip(STATES, [*pos.flat(), *vel.flat()], strict=True)}
    guards = [_guard_step(e) for e in m.events]
    out = g.substitute([*accel, *guards], steps)
    accel, guards = out[:3], out[3:]
    d_rtn = []
    for e in basis:
        d = g.zero
        for c, x in zip(e.flat(), accel, strict=True):
            d = g.add(d, g.mul(g.from_sympy(c), x))
        d_rtn.append(d)
    d_syms = sp.symbols("_D_r _D_t _D_n", real=True)
    gauss = gauss_equinoctial if coordinates == "equinoctial" else gauss_keplerian
    rates = [g.from_sympy(r, symbols=dict(zip(d_syms, d_rtn, strict=True))) for r in gauss(el, mu, d_syms)]
    events = [hvc.Event(guard=gd, name=e.name) for gd, e in zip(guards, m.events, strict=True)]
    return rates, events

def averaged_rates(graph: hvc.Graph, coordinates: Coordinates, states: Sequence[str], accel: Sequence[int],
                   mu: float, nodes: int) -> list[int]:
    """The mean elements' rates: Gauss's equations averaged over the revolution centred on now.

    The average runs along the Keplerian orbit of the mean elements, each force taken at the
    time the orbit passes.

    Parameters
    ----------
    graph : hvc.Graph
        The graph to record on.
    coordinates : Coordinates
        Which elements the states are.
    states : Sequence[str]
        The elements' names.
    accel : Sequence[int]
        The perturbing acceleration's components, as steps.
    mu : float
        Gravitational parameter of the central body, km^3/s^2.
    nodes : int
        Number of Gauss-Legendre points over the revolution.

    Returns
    -------
    list[int]
        One rate per mean element.
    """
    g = graph
    el = sp.symbols(states, real=True)
    s, t, ecc = sp.Symbol(_AVERAGE, real=True), sp.Symbol("t", real=True), sp.Symbol("_ecc", real=True)
    if coordinates == "equinoctial":
        p, f, gg, h, k, lam = el
        n = sp.sqrt(mu * (1 - f ** 2 - gg ** 2) ** 3 / p ** 3)
        ecc_step = g.call(ECCENTRIC_LONGITUDE, [g.from_sympy(lam + s), g.input("f"), g.input("g")])
        true = true_longitude(ecc, f, gg)
        angle = sp.Symbol("_L", real=True)
        osc = (p, f, gg, h, k, angle)
        mean = mean_longitude(f, gg, angle)
    else:
        a, e, i, raan, argp, mean_anom = el
        n = sp.sqrt(mu / a ** 3)
        ecc_step = g.call(ECCENTRIC_ANOMALY, [g.from_sympy(mean_anom + s), g.input("e")])
        true = true_anomaly(ecc, e)
        angle = sp.Symbol("_nu", real=True)
        osc = (a, e, i, raan, argp, angle)
        mean = mean_anomaly(e, angle)
    # the true angle at the node
    at: dict[sp.Basic | str, int] = {angle: g.from_sympy(true, symbols={ecc: ecc_step})}
    pos, vel, basis = orbit(coordinates, osc, mu)
    steps = {name: g.from_sympy(x, symbols=at) for name, x in zip(STATES, [*pos.flat(), *vel.flat()], strict=True)}
    steps["t"] = g.from_sympy(t + s / n)
    accel = g.substitute(accel, steps)
    d_rtn = []
    for b in basis:
        d = g.zero
        for c, x in zip(b.flat(), accel, strict=True):
            d = g.add(d, g.mul(g.from_sympy(c, symbols=at), x))
        d_rtn.append(d)
    d_syms = sp.symbols("_D_r _D_t _D_n", real=True)
    gauss = gauss_equinoctial if coordinates == "equinoctial" else gauss_keplerian
    rates = gauss(osc, mu, d_syms)
    # the perturbation alone: the true angle's two-body rate taken out, and the mean
    # angle's from the true one's and the elements' it depends on
    rates[5] = rates[5] - rates[5].subs(dict.fromkeys(d_syms, 0))
    mean_rate = sum(sp.diff(mean, x) * r for x, r in zip(osc, rates, strict=True) if mean.has(x))
    bodies = [g.from_sympy(r, symbols={**at, **dict(zip(d_syms, d_rtn, strict=True))})
              for r in [*rates[:5], mean_rate]]
    xs, ws = hvc.gauss_legendre(nodes, -math.pi, math.pi)
    ws = [w / (2 * math.pi) for w in ws]
    out = [g.quadrature(b, _AVERAGE, xs, ws) for b in bodies]
    out[5] = g.add(g.from_sympy(n), out[5])
    return out
