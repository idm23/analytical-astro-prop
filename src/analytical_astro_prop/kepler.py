"""Kepler's equation on a graph: the eccentric anomaly from the mean anomaly.

:data:`ECCENTRIC_LONGITUDE` solves the equinoctial form ``K - f sin K + g cos K = lam``
for the eccentric longitude ``K`` given the mean longitude ``lam`` and ``(f, g)``, and
:data:`ECCENTRIC_ANOMALY` the classical ``E - e sin E = M``. Both are
:class:`~hybrid_variational_compiler.Extern`\\ s: Newton's method in C (and NumPy), with
partial derivatives from the implicit function theorem, written with the extern
itself, so every order of derivative is exact::

    dK/dlam = 1/D,   dK/df = sin K / D,   dK/dg = -cos K / D,   D = 1 - f cos K - g sin K
    dE/dM = 1/D,     dE/de = sin E / D,                         D = 1 - e cos E

:func:`true_longitude` and :func:`mean_longitude` (and their Keplerian counterparts)
map between the true and mean angles in closed form.
"""

import numpy as np
import sympy as sp

import hybrid_variational_compiler as hvc

_ITERATIONS = 60


def _newton_K(lam, f, g):
    lam, f, g = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (lam, f, g)))
    K = lam.copy()
    for _ in range(_ITERATIONS):
        step = (K - f * np.sin(K) + g * np.cos(K) - lam) / (1 - f * np.cos(K) - g * np.sin(K))
        K = K - step
        if np.all(np.abs(step) <= 1e-15 * (1 + np.abs(K))):
            break
    return K if K.ndim else float(K)


def _newton_E(M, e):
    M, e = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (M, e)))
    E = M.copy()
    for _ in range(_ITERATIONS):
        step = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E = E - step
        if np.all(np.abs(step) <= 1e-15 * (1 + np.abs(E))):
            break
    return E if E.ndim else float(E)


def _partials_K(graph, args):
    lam, f, g = args
    K = graph.call(ECCENTRIC_LONGITUDE, args)
    s, c = graph.unary("sin", K), graph.unary("cos", K)
    D = graph.sub(graph.one, graph.add(graph.mul(f, c), graph.mul(g, s)))
    return [graph.div(graph.one, D), graph.div(s, D), graph.neg(graph.div(c, D))]


def _partials_E(graph, args):
    M, e = args
    E = graph.call(ECCENTRIC_ANOMALY, args)
    D = graph.sub(graph.one, graph.mul(e, graph.unary("cos", E)))
    return [graph.div(graph.one, D), graph.div(graph.unary("sin", E), D)]


_C_K = f"""static double aap_kepler_K(double lam, double f, double g) {{
    double K = lam;
    for (int i = 0; i < {_ITERATIONS}; ++i) {{
        const double s = sin(K), c = cos(K);
        const double step = (K - f * s + g * c - lam) / (1.0 - f * c - g * s);
        K -= step;
        if (fabs(step) <= 1e-15 * (1.0 + fabs(K))) break;
    }}
    return K;
}}"""

_C_E = f"""static double aap_kepler_E(double M, double e) {{
    double E = M;
    for (int i = 0; i < {_ITERATIONS}; ++i) {{
        const double step = (E - e * sin(E) - M) / (1.0 - e * cos(E));
        E -= step;
        if (fabs(step) <= 1e-15 * (1.0 + fabs(E))) break;
    }}
    return E;
}}"""

ECCENTRIC_LONGITUDE = hvc.Extern("aap_kepler_K", 3, _newton_K, _partials_K, c_source=_C_K)
ECCENTRIC_ANOMALY = hvc.Extern("aap_kepler_E", 2, _newton_E, _partials_E, c_source=_C_E)


def true_longitude(K, f, g):
    """The true longitude ``L`` from the eccentric longitude ``K`` (SymPy)."""
    es, ec = f * sp.sin(K) - g * sp.cos(K), f * sp.cos(K) + g * sp.sin(K)
    return K + 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) - ec))


def mean_longitude(f, g, L):
    """The mean longitude ``lam`` from the true longitude ``L`` (SymPy)."""
    es, ec = f * sp.sin(L) - g * sp.cos(L), f * sp.cos(L) + g * sp.sin(L)
    K = L - 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) + ec))
    return K - f * sp.sin(K) + g * sp.cos(K)


def true_anomaly(E, e):
    """The true anomaly ``nu`` from the eccentric anomaly ``E`` (SymPy)."""
    return E + 2 * sp.atan(e * sp.sin(E) / (1 + sp.sqrt(1 - e ** 2) - e * sp.cos(E)))


def mean_anomaly(e, nu):
    """The mean anomaly ``M`` from the true anomaly ``nu`` (SymPy)."""
    E = nu - 2 * sp.atan(e * sp.sin(nu) / (1 + sp.sqrt(1 - e ** 2) + e * sp.cos(nu)))
    return E - e * sp.sin(E)


def mean_from_true(coordinates, x):
    """The elements ``x`` (NumPy) with their true angle (``L`` or ``nu``) made the mean one
    (``lam`` or ``M``): the same orbit and point."""
    x = np.array(x, dtype=float)
    if coordinates == "equinoctial":
        f, g, L = x[1], x[2], x[5]
        es, ec = f * np.sin(L) - g * np.cos(L), f * np.cos(L) + g * np.sin(L)
        K = L - 2 * np.arctan(es / (1 + np.sqrt(1 - f * f - g * g) + ec))
        x[5] = K - f * np.sin(K) + g * np.cos(K)
    else:
        e, nu = x[1], x[5]
        E = nu - 2 * np.arctan(e * np.sin(nu) / (1 + np.sqrt(1 - e * e) + e * np.cos(nu)))
        x[5] = E - e * np.sin(E)
    return x


def true_from_mean(coordinates, x):
    """The inverse of :func:`mean_from_true`."""
    x = np.array(x, dtype=float)
    if coordinates == "equinoctial":
        f, g = x[1], x[2]
        K = _newton_K(x[5], f, g)
        es, ec = f * np.sin(K) - g * np.cos(K), f * np.cos(K) + g * np.sin(K)
        x[5] = K + 2 * np.arctan(es / (1 + np.sqrt(1 - f * f - g * g) - ec))
    else:
        e = x[1]
        E = _newton_E(x[5], e)
        x[5] = E + 2 * np.arctan(e * np.sin(E) / (1 + np.sqrt(1 - e * e) - e * np.cos(E)))
    return x
