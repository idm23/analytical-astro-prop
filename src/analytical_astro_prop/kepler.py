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

from collections.abc import Sequence
from typing import Literal, TypeAlias

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
import sympy as sp

from analytical_astro_prop.types import FloatArray, Scalar

_ITERATIONS = 60

#: The orbital elements a state is in.
Coordinates: TypeAlias = Literal["equinoctial", "keplerian"]


def _newton_ecc_lon(lam: npt.ArrayLike, f: npt.ArrayLike, g: npt.ArrayLike) -> FloatArray | float:
    lam, f, g = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (lam, f, g)))
    ecc_lon = lam.copy()
    for _ in range(_ITERATIONS):
        s, c = np.sin(ecc_lon), np.cos(ecc_lon)
        step = (ecc_lon - f * s + g * c - lam) / (1 - f * c - g * s)
        ecc_lon = ecc_lon - step
        if np.all(np.abs(step) <= 1e-15 * (1 + np.abs(ecc_lon))):
            break
    return ecc_lon if ecc_lon.ndim else float(ecc_lon)


def _newton_ecc_anom(mean_anom: npt.ArrayLike, e: npt.ArrayLike) -> FloatArray | float:
    mean_anom, e = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (mean_anom, e)))
    ecc_anom = mean_anom.copy()
    for _ in range(_ITERATIONS):
        step = (ecc_anom - e * np.sin(ecc_anom) - mean_anom) / (1 - e * np.cos(ecc_anom))
        ecc_anom = ecc_anom - step
        if np.all(np.abs(step) <= 1e-15 * (1 + np.abs(ecc_anom))):
            break
    return ecc_anom if ecc_anom.ndim else float(ecc_anom)


def _partials_ecc_lon(graph: hvc.Graph, args: Sequence[int]) -> list[int]:
    _lam, f, g = args
    ecc_lon = graph.call(ECCENTRIC_LONGITUDE, args)
    s, c = graph.unary("sin", ecc_lon), graph.unary("cos", ecc_lon)
    denom = graph.sub(graph.one, graph.add(graph.mul(f, c), graph.mul(g, s)))
    return [graph.div(graph.one, denom), graph.div(s, denom), graph.neg(graph.div(c, denom))]


def _partials_ecc_anom(graph: hvc.Graph, args: Sequence[int]) -> list[int]:
    _mean_anom, e = args
    ecc_anom = graph.call(ECCENTRIC_ANOMALY, args)
    denom = graph.sub(graph.one, graph.mul(e, graph.unary("cos", ecc_anom)))
    return [graph.div(graph.one, denom), graph.div(graph.unary("sin", ecc_anom), denom)]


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

ECCENTRIC_LONGITUDE = hvc.Extern("aap_kepler_K", 3, _newton_ecc_lon, _partials_ecc_lon, c_source=_C_K)
ECCENTRIC_ANOMALY = hvc.Extern("aap_kepler_E", 2, _newton_ecc_anom, _partials_ecc_anom, c_source=_C_E)


def true_longitude(ecc_lon: Scalar, f: Scalar, g: Scalar) -> sp.Expr:
    """The true longitude ``L`` from the eccentric longitude ``K`` (SymPy).

    Parameters
    ----------
    ecc_lon : Scalar
        Eccentric longitude, rad.
    f : Scalar
        Element ``f``, the eccentricity vector's x component.
    g : Scalar
        Element ``g``, the eccentricity vector's y component.

    Returns
    -------
    sp.Expr
        The true longitude.
    """
    es, ec = f * sp.sin(ecc_lon) - g * sp.cos(ecc_lon), f * sp.cos(ecc_lon) + g * sp.sin(ecc_lon)
    return ecc_lon + 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) - ec))


def mean_longitude(f: Scalar, g: Scalar, lon: Scalar) -> sp.Expr:
    """The mean longitude ``lam`` from the true longitude ``L`` (SymPy).

    Parameters
    ----------
    f : Scalar
        Element ``f``, the eccentricity vector's x component.
    g : Scalar
        Element ``g``, the eccentricity vector's y component.
    lon : Scalar
        True longitude, rad.

    Returns
    -------
    sp.Expr
        The mean longitude.
    """
    es, ec = f * sp.sin(lon) - g * sp.cos(lon), f * sp.cos(lon) + g * sp.sin(lon)
    ecc_lon = lon - 2 * sp.atan(es / (1 + sp.sqrt(1 - f ** 2 - g ** 2) + ec))
    return ecc_lon - f * sp.sin(ecc_lon) + g * sp.cos(ecc_lon)


def true_anomaly(ecc_anom: Scalar, e: Scalar) -> sp.Expr:
    """The true anomaly ``nu`` from the eccentric anomaly ``E`` (SymPy).

    Parameters
    ----------
    ecc_anom : Scalar
        Eccentric anomaly, rad.
    e : Scalar
        Eccentricity.

    Returns
    -------
    sp.Expr
        The true anomaly.
    """
    return ecc_anom + 2 * sp.atan(e * sp.sin(ecc_anom) / (1 + sp.sqrt(1 - e ** 2) - e * sp.cos(ecc_anom)))


def mean_anomaly(e: Scalar, nu: Scalar) -> sp.Expr:
    """The mean anomaly ``M`` from the true anomaly ``nu`` (SymPy).

    Parameters
    ----------
    e : Scalar
        Eccentricity.
    nu : Scalar
        True anomaly, rad.

    Returns
    -------
    sp.Expr
        The mean anomaly.
    """
    ecc_anom = nu - 2 * sp.atan(e * sp.sin(nu) / (1 + sp.sqrt(1 - e ** 2) + e * sp.cos(nu)))
    return ecc_anom - e * sp.sin(ecc_anom)


def mean_from_true(coordinates: Coordinates, x: npt.ArrayLike) -> FloatArray:
    """The elements ``x`` (NumPy) with their true angle (``L`` or ``nu``) made the mean one
    (``lam`` or ``M``): the same orbit and point.

    Parameters
    ----------
    coordinates : Coordinates
        Which elements ``x`` holds.
    x : npt.ArrayLike
        The elements, the true angle last.

    Returns
    -------
    FloatArray
        The elements, the mean angle last.
    """
    x = np.array(x, dtype=float)
    if coordinates == "equinoctial":
        f, g, lon = x[1], x[2], x[5]
        es, ec = f * np.sin(lon) - g * np.cos(lon), f * np.cos(lon) + g * np.sin(lon)
        ecc_lon = lon - 2 * np.arctan(es / (1 + np.sqrt(1 - f * f - g * g) + ec))
        x[5] = ecc_lon - f * np.sin(ecc_lon) + g * np.cos(ecc_lon)
    else:
        e, nu = x[1], x[5]
        ecc_anom = nu - 2 * np.arctan(e * np.sin(nu) / (1 + np.sqrt(1 - e * e) + e * np.cos(nu)))
        x[5] = ecc_anom - e * np.sin(ecc_anom)
    return x


def true_from_mean(coordinates: Coordinates, x: npt.ArrayLike) -> FloatArray:
    """The inverse of :func:`mean_from_true`.

    Parameters
    ----------
    coordinates : Coordinates
        Which elements ``x`` holds.
    x : npt.ArrayLike
        The elements, the mean angle last.

    Returns
    -------
    FloatArray
        The elements, the true angle last.
    """
    x = np.array(x, dtype=float)
    if coordinates == "equinoctial":
        f, g = x[1], x[2]
        ecc_lon = _newton_ecc_lon(x[5], f, g)
        es, ec = f * np.sin(ecc_lon) - g * np.cos(ecc_lon), f * np.cos(ecc_lon) + g * np.sin(ecc_lon)
        x[5] = ecc_lon + 2 * np.arctan(es / (1 + np.sqrt(1 - f * f - g * g) - ec))
    else:
        e = x[1]
        ecc_anom = _newton_ecc_anom(x[5], e)
        x[5] = ecc_anom + 2 * np.arctan(e * np.sin(ecc_anom) / (1 + np.sqrt(1 - e * e) - e * np.cos(ecc_anom)))
    return x
