"""Orbital elements: Keplerian, Cartesian and modified equinoctial.

Modified equinoctial elements (Walker, Ireland & Owens 1985) are

    p = a (1 - e^2)                    semi-latus rectum
    f = e cos(omega + Omega)           g = e sin(omega + Omega)
    h = tan(i/2) cos Omega             k = tan(i/2) sin Omega
    L = Omega + omega + nu             true longitude

and are regular for circular and equatorial orbits (only i = 180 deg is singular),
which is why low-thrust transfers are usually solved in them: five of the six move
slowly, and only ``L`` turns once per revolution.

The equinoctial frame: ``f_hat`` and ``g_hat`` span the orbit plane (``f_hat`` points
where ``L = 0``), and ``w_hat = f_hat x g_hat`` is the orbit normal,

    f_hat = (1 + h^2 - k^2, 2hk, -2k) / s^2
    g_hat = (2hk, 1 - h^2 + k^2, 2h) / s^2
    w_hat = (2k, -2h, 1 - h^2 - k^2) / s^2,      s^2 = 1 + h^2 + k^2.

The NumPy functions take and return arrays; :func:`symbolic_equinoctial_to_cartesian`
and :func:`symbolic_keplerian_to_cartesian` give the same maps as SymPy expressions.
"""

import numpy as np
import numpy.typing as npt
import sympy as sp

from analytical_astro_prop.types import FloatArray, Scalar


def _frame(h: Scalar, k: Scalar) -> tuple[list[Scalar], list[Scalar], list[Scalar]]:
    s2 = 1 + h ** 2 + k ** 2
    fh = [(1 + h ** 2 - k ** 2) / s2, 2 * h * k / s2, -2 * k / s2]
    gh = [2 * h * k / s2, (1 - h ** 2 + k ** 2) / s2, 2 * h / s2]
    wh = [2 * k / s2, -2 * h / s2, (1 - h ** 2 - k ** 2) / s2]
    return fh, gh, wh


def equinoctial_frame(h: Scalar, k: Scalar) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """``(f_hat, g_hat, w_hat)`` as SymPy 3-vectors (or numbers, for numbers).

    Parameters
    ----------
    h : Scalar
        Element ``h``, the node vector's x component.
    k : Scalar
        Element ``k``, the node vector's y component.

    Returns
    -------
    tuple[sp.Matrix, sp.Matrix, sp.Matrix]
        The equinoctial frame's axes; ``w_hat`` is the orbit normal.
    """
    fh, gh, wh = _frame(h, k)
    return sp.Matrix(fh), sp.Matrix(gh), sp.Matrix(wh)


def symbolic_equinoctial_to_cartesian(p: Scalar, f: Scalar, g: Scalar, h: Scalar, k: Scalar, lon: Scalar,
                                      mu: Scalar) -> tuple[sp.Matrix, sp.Matrix]:
    """Position and velocity (SymPy 3-vectors) from modified equinoctial elements.

    Parameters
    ----------
    p : Scalar
        Semi-latus rectum.
    f : Scalar
        Element ``f``, the eccentricity vector's x component.
    g : Scalar
        Element ``g``, the eccentricity vector's y component.
    h : Scalar
        Element ``h``, the node vector's x component.
    k : Scalar
        Element ``k``, the node vector's y component.
    lon : Scalar
        True longitude, rad.
    mu : Scalar
        Gravitational parameter of the central body.

    Returns
    -------
    tuple[sp.Matrix, sp.Matrix]
        Position and velocity.
    """
    fh, gh, _ = equinoctial_frame(h, k)
    w = 1 + f * sp.cos(lon) + g * sp.sin(lon)
    r = p / w
    pos = r * (sp.cos(lon) * fh + sp.sin(lon) * gh)
    vel = sp.sqrt(mu / p) * (-(g + sp.sin(lon)) * fh + (f + sp.cos(lon)) * gh)
    return sp.Matrix(pos), sp.Matrix(vel)


def equinoctial_to_cartesian(mee: npt.ArrayLike, mu: float) -> tuple[FloatArray, FloatArray]:
    """``(r, v)`` from ``mee = (p, f, g, h, k, L)`` (NumPy).

    Parameters
    ----------
    mee : npt.ArrayLike
        The elements ``(p, f, g, h, k, L)``.
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Position and velocity.
    """
    p, f, g, h, k, lon = np.asarray(mee, dtype=float)
    fh, gh, _ = (np.array(v) for v in _frame(h, k))
    w = 1 + f * np.cos(lon) + g * np.sin(lon)
    r = p / w * (np.cos(lon) * fh + np.sin(lon) * gh)
    v = np.sqrt(mu / p) * (-(g + np.sin(lon)) * fh + (f + np.cos(lon)) * gh)
    return r, v


def cartesian_to_equinoctial(r: npt.ArrayLike, v: npt.ArrayLike, mu: float) -> FloatArray:
    """``(p, f, g, h, k, L)`` from position and velocity (NumPy); ``L`` in (-pi, pi].

    Parameters
    ----------
    r : npt.ArrayLike
        Position.
    v : npt.ArrayLike
        Velocity.
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    FloatArray
        The elements.
    """
    r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    hv = np.cross(r, v)
    hn = np.linalg.norm(hv)
    p = hn ** 2 / mu
    w = hv / hn                                    # (sin i sin O, -sin i cos O, cos i)
    if w[2] <= -1 + 1e-14:
        raise ValueError("retrograde equatorial orbit: modified equinoctial elements are singular")
    h, k = -w[1] / (1 + w[2]), w[0] / (1 + w[2])
    fh, gh, _ = (np.array(x) for x in _frame(h, k))
    e = np.cross(v, hv) / mu - r / np.linalg.norm(r)
    return np.array([p, e @ fh, e @ gh, h, k, np.arctan2(r @ gh, r @ fh)])


def perifocal_axes(i: Scalar, raan: Scalar, argp: Scalar) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """``(P, Q, W)``: the unit vectors to the periapsis, 90 degrees ahead of it in the
    orbit plane, and along the orbit normal (SymPy 3-vectors, or numbers).

    Parameters
    ----------
    i : Scalar
        Inclination, rad.
    raan : Scalar
        Right ascension of the ascending node, rad.
    argp : Scalar
        Argument of periapsis, rad.

    Returns
    -------
    tuple[sp.Matrix, sp.Matrix, sp.Matrix]
        The three axes.
    """
    ci, si, co, so, cw, sw = (sp.cos(i), sp.sin(i), sp.cos(raan), sp.sin(raan),
                              sp.cos(argp), sp.sin(argp))
    p_hat = sp.Matrix([co * cw - so * sw * ci, so * cw + co * sw * ci, sw * si])
    q_hat = sp.Matrix([-co * sw - so * cw * ci, -so * sw + co * cw * ci, cw * si])
    w_hat = sp.Matrix([so * si, -co * si, ci])
    return p_hat, q_hat, w_hat


def symbolic_keplerian_to_cartesian(a: Scalar, e: Scalar, i: Scalar, raan: Scalar, argp: Scalar, nu: Scalar,
                                    mu: Scalar) -> tuple[sp.Matrix, sp.Matrix]:
    """Position and velocity (SymPy 3-vectors) from Keplerian elements (``nu`` the true
    anomaly).

    Parameters
    ----------
    a : Scalar
        Semi-major axis.
    e : Scalar
        Eccentricity.
    i : Scalar
        Inclination, rad.
    raan : Scalar
        Right ascension of the ascending node, rad.
    argp : Scalar
        Argument of periapsis, rad.
    nu : Scalar
        True anomaly, rad.
    mu : Scalar
        Gravitational parameter of the central body.

    Returns
    -------
    tuple[sp.Matrix, sp.Matrix]
        Position and velocity.
    """
    p_hat, q_hat, _ = perifocal_axes(i, raan, argp)
    p = a * (1 - e ** 2)
    r = p / (1 + e * sp.cos(nu))
    pos = r * (sp.cos(nu) * p_hat + sp.sin(nu) * q_hat)
    vel = sp.sqrt(mu / p) * (-sp.sin(nu) * p_hat + (e + sp.cos(nu)) * q_hat)
    return sp.Matrix(pos), sp.Matrix(vel)


def keplerian_to_cartesian(kep: npt.ArrayLike, mu: float) -> tuple[FloatArray, FloatArray]:
    """``(r, v)`` from ``kep = (a, e, i, raan, argp, nu)`` (NumPy).

    Parameters
    ----------
    kep : npt.ArrayLike
        The elements ``(a, e, i, raan, argp, nu)``.
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        Position and velocity.
    """
    return equinoctial_to_cartesian(keplerian_to_equinoctial(*np.asarray(kep, dtype=float)), mu)


def cartesian_to_keplerian(r: npt.ArrayLike, v: npt.ArrayLike, mu: float) -> FloatArray:
    """``(a, e, i, raan, argp, nu)`` from position and velocity (NumPy); for a circular
    or equatorial orbit the undefined angles are taken as zero.

    Parameters
    ----------
    r : npt.ArrayLike
        Position.
    v : npt.ArrayLike
        Velocity.
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    FloatArray
        The elements, angles in rad.
    """
    return equinoctial_to_keplerian(cartesian_to_equinoctial(r, v, mu))


def keplerian_to_equinoctial(a: float, e: float, i: float, raan: float, argp: float, nu: float) -> FloatArray:
    """``(p, f, g, h, k, L)`` from Keplerian elements (angles in radians).

    Parameters
    ----------
    a : float
        Semi-major axis.
    e : float
        Eccentricity.
    i : float
        Inclination, rad.
    raan : float
        Right ascension of the ascending node, rad.
    argp : float
        Argument of periapsis, rad.
    nu : float
        True anomaly, rad.

    Returns
    -------
    FloatArray
        The elements.
    """
    return np.array([a * (1 - e ** 2), e * np.cos(argp + raan), e * np.sin(argp + raan),
                     np.tan(i / 2) * np.cos(raan), np.tan(i / 2) * np.sin(raan),
                     raan + argp + nu])


def equinoctial_to_keplerian(mee: npt.ArrayLike) -> FloatArray:
    """``(a, e, i, raan, argp, nu)`` from ``(p, f, g, h, k, L)``; for a circular or
    equatorial orbit the undefined angles are taken as zero.

    Parameters
    ----------
    mee : npt.ArrayLike
        The elements ``(p, f, g, h, k, L)``.

    Returns
    -------
    FloatArray
        The elements, angles in rad.
    """
    p, f, g, h, k, lon = np.asarray(mee, dtype=float)
    e = np.hypot(f, g)
    i = 2 * np.arctan(np.hypot(h, k))
    raan = np.arctan2(k, h) if np.hypot(h, k) > 0 else 0.0
    lon_peri = np.arctan2(g, f) if e > 0 else 0.0
    return np.array([p / (1 - e ** 2), e, i, raan, lon_peri - raan, lon - lon_peri])
