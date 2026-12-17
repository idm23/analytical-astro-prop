"""Equations of motion, Cartesian and modified equinoctial.

Both take a :class:`~analytical_astro_prop.forces.Gravity` and an optional extra
acceleration (a thrust ``T delta / m`` times its direction, say): in the inertial frame for
:func:`cartesian`, and in the radial / transverse / normal frame for
:func:`equinoctial`, which is the frame a thrust direction is usually given in.
The mass equation, if any, belongs to the caller.
"""

from collections.abc import Sequence

import sympy as sp

from analytical_astro_prop.elements import equinoctial_frame, symbolic_equinoctial_to_cartesian
from analytical_astro_prop.forces import Gravity, components
from analytical_astro_prop.types import Scalar, VectorLike


def cartesian(gravity: Gravity, r: VectorLike, v: VectorLike, thrust: VectorLike | None = None) -> list[sp.Expr]:
    """``d(r, v)/dt``: the six rates, as a list of SymPy expressions. ``thrust`` is an
    inertial acceleration (3-vector) added to gravity's.

    Parameters
    ----------
    gravity : Gravity
        The gravity model.
    r : VectorLike
        Position.
    v : VectorLike
        Velocity.
    thrust : VectorLike | None, default None
        Extra inertial acceleration.

    Returns
    -------
    list[sp.Expr]
        The rates of position, then of velocity.
    """
    a = gravity.acceleration(sp.Matrix(r))
    if thrust is not None:
        a = sp.Matrix(a + sp.Matrix(thrust))
    return [*components(v), *components(a)]


def equinoctial(gravity: Gravity, mee: Sequence[Scalar], thrust: VectorLike | None = None) -> list[sp.Expr]:
    """``d(p, f, g, h, k, L)/dt``: Gauss's variational equations in modified equinoctial
    elements (Walker, Ireland & Owens 1985; Betts 2010 eq. 6.35), as a list of SymPy
    expressions.

    The perturbing acceleration ``Delta = (D_r, D_t, D_n)`` in the radial / transverse /
    normal frame is gravity's beyond the point mass, projected on that frame, plus
    ``thrust`` (a 3-vector in the same frame)::

        q = 1 + f cos L + g sin L,   s^2 = 1 + h^2 + k^2,   z = h sin L - k cos L
        p' = 2 p / q sqrt(p/mu) D_t
        f' = sqrt(p/mu) (  D_r sin L + ((q + 1) cos L + f) D_t / q - z g D_n / q)
        g' = sqrt(p/mu) (- D_r cos L + ((q + 1) sin L + g) D_t / q + z f D_n / q)
        h' = sqrt(p/mu) s^2 cos L D_n / (2 q)
        k' = sqrt(p/mu) s^2 sin L D_n / (2 q)
        L' = sqrt(mu p) (q / p)^2 + sqrt(p/mu) z D_n / q

    Parameters
    ----------
    gravity : Gravity
        The gravity model.
    mee : Sequence[Scalar]
        The elements ``(p, f, g, h, k, L)``.
    thrust : VectorLike | None, default None
        Extra acceleration, radial / transverse / normal.

    Returns
    -------
    list[sp.Expr]
        The elements' rates.
    """
    p, f, g, h, k, lon = mee
    mu = gravity.mu
    accel = sp.zeros(3, 1)
    if gravity.J:
        pos, _ = symbolic_equinoctial_to_cartesian(p, f, g, h, k, lon, mu)
        fh, gh, wh = equinoctial_frame(h, k)
        ir = sp.Matrix(sp.cos(lon) * fh + sp.sin(lon) * gh)
        it = sp.Matrix(-sp.sin(lon) * fh + sp.cos(lon) * gh)
        a = gravity.perturbation(pos)
        accel = accel + sp.Matrix([ir.dot(a), it.dot(a), wh.dot(a)])
    if thrust is not None:
        accel = accel + sp.Matrix(thrust)
    return gauss_equinoctial(mee, mu, accel)


def gauss_equinoctial(mee: Sequence[Scalar], mu: Scalar, accel: VectorLike) -> list[sp.Expr]:
    """``d(p, f, g, h, k, L)/dt`` under the perturbing acceleration ``D = (D_r, D_t, D_n)``
    (radial / transverse / normal, beyond the point mass ``mu``): Gauss's variational
    equations in modified equinoctial elements, as in :func:`equinoctial`.

    Parameters
    ----------
    mee : Sequence[Scalar]
        The elements ``(p, f, g, h, k, L)``.
    mu : Scalar
        Gravitational parameter of the central body.
    accel : VectorLike
        The perturbing acceleration.

    Returns
    -------
    list[sp.Expr]
        The elements' rates.
    """
    p, f, g, h, k, lon = mee
    d_r, d_t, d_n = components(accel)
    q = 1 + f * sp.cos(lon) + g * sp.sin(lon)
    s2 = 1 + h ** 2 + k ** 2
    z = h * sp.sin(lon) - k * sp.cos(lon)
    sq = sp.sqrt(p / mu)
    return [
        2 * p / q * sq * d_t,
        sq * (d_r * sp.sin(lon) + ((q + 1) * sp.cos(lon) + f) * d_t / q - z * g * d_n / q),
        sq * (-d_r * sp.cos(lon) + ((q + 1) * sp.sin(lon) + g) * d_t / q + z * f * d_n / q),
        sq * s2 * sp.cos(lon) * d_n / (2 * q),
        sq * s2 * sp.sin(lon) * d_n / (2 * q),
        sp.sqrt(mu * p) * (q / p) ** 2 + sq * z * d_n / q,
    ]


def gauss_keplerian(kep: Sequence[Scalar], mu: Scalar, accel: VectorLike) -> list[sp.Expr]:
    """``d(a, e, i, raan, argp, nu)/dt`` under the perturbing acceleration
    ``D = (D_r, D_t, D_n)`` (radial / transverse / normal, beyond the point mass ``mu``):
    Gauss's variational equations in Keplerian elements with the true anomaly (Battin
    1999, sec. 10.3; Vallado 2013, eq. 9-24), singular for circular (``e = 0``) and
    equatorial (``sin i = 0``) orbits::

        p = a (1 - e^2),   h = sqrt(mu p),   r = p / (1 + e cos nu),   u = argp + nu
        a'    = 2 a^2 / h (e sin nu D_r + p / r D_t)
        e'    = (p sin nu D_r + ((p + r) cos nu + r e) D_t) / h
        i'    = r cos u D_n / h
        raan' = r sin u D_n / (h sin i)
        argp' = (-p cos nu D_r + (p + r) sin nu D_t) / (h e) - r sin u cos i D_n / (h sin i)
        nu'   = h / r^2 + (p cos nu D_r - (p + r) sin nu D_t) / (h e)

    Parameters
    ----------
    kep : Sequence[Scalar]
        The elements ``(a, e, i, raan, argp, nu)``.
    mu : Scalar
        Gravitational parameter of the central body.
    accel : VectorLike
        The perturbing acceleration.

    Returns
    -------
    list[sp.Expr]
        The elements' rates.
    """
    a, e, i, _raan, argp, nu = kep
    d_r, d_t, d_n = components(accel)
    p = a * (1 - e ** 2)
    h = sp.sqrt(mu * p)
    r = p / (1 + e * sp.cos(nu))
    u = argp + nu
    return [
        2 * a ** 2 / h * (e * sp.sin(nu) * d_r + p / r * d_t),
        (p * sp.sin(nu) * d_r + ((p + r) * sp.cos(nu) + r * e) * d_t) / h,
        r * sp.cos(u) * d_n / h,
        r * sp.sin(u) * d_n / (h * sp.sin(i)),
        (-p * sp.cos(nu) * d_r + (p + r) * sp.sin(nu) * d_t) / (h * e)
        - r * sp.sin(u) * sp.cos(i) * d_n / (h * sp.sin(i)),
        h / r ** 2 + (p * sp.cos(nu) * d_r - (p + r) * sp.sin(nu) * d_t) / (h * e),
    ]
