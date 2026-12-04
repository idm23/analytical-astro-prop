"""Equations of motion, Cartesian and modified equinoctial.

Both take a :class:`~analytical_astro_prop.forces.Gravity` and an optional extra
acceleration (a thrust ``T delta / m`` times its direction, say): in the inertial frame for
:func:`cartesian`, and in the radial / transverse / normal frame for
:func:`equinoctial`, which is the frame a thrust direction is usually given in.
The mass equation, if any, belongs to the caller.
"""

import sympy as sp

from analytical_astro_prop.elements import equinoctial_frame, symbolic_equinoctial_to_cartesian


def cartesian(gravity, r, v, thrust=None):
    """``d(r, v)/dt``: the six rates, as a list of SymPy expressions. ``thrust`` is an
    inertial acceleration (3-vector) added to gravity's."""
    a = gravity.acceleration(sp.Matrix(r))
    if thrust is not None:
        a = a + sp.Matrix(thrust)
    return [*v, *a]


def equinoctial(gravity, mee, thrust=None):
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
    """
    p, f, g, h, k, L = mee
    mu = gravity.mu
    D = sp.zeros(3, 1)
    if gravity.J:
        pos, _ = symbolic_equinoctial_to_cartesian(p, f, g, h, k, L, mu)
        fh, gh, wh = equinoctial_frame(h, k)
        ir = sp.cos(L) * fh + sp.sin(L) * gh
        it = -sp.sin(L) * fh + sp.cos(L) * gh
        a = gravity.perturbation(pos)
        D = D + sp.Matrix([ir.dot(a), it.dot(a), wh.dot(a)])
    if thrust is not None:
        D = D + sp.Matrix(thrust)
    return gauss_equinoctial(mee, mu, D)


def gauss_equinoctial(mee, mu, D):
    """``d(p, f, g, h, k, L)/dt`` under the perturbing acceleration ``D = (D_r, D_t, D_n)``
    (radial / transverse / normal, beyond the point mass ``mu``): Gauss's variational
    equations in modified equinoctial elements, as in :func:`equinoctial`."""
    p, f, g, h, k, L = mee
    Dr, Dt, Dn = D
    q = 1 + f * sp.cos(L) + g * sp.sin(L)
    s2 = 1 + h ** 2 + k ** 2
    z = h * sp.sin(L) - k * sp.cos(L)
    sq = sp.sqrt(p / mu)
    return [
        2 * p / q * sq * Dt,
        sq * (Dr * sp.sin(L) + ((q + 1) * sp.cos(L) + f) * Dt / q - z * g * Dn / q),
        sq * (-Dr * sp.cos(L) + ((q + 1) * sp.sin(L) + g) * Dt / q + z * f * Dn / q),
        sq * s2 * sp.cos(L) * Dn / (2 * q),
        sq * s2 * sp.sin(L) * Dn / (2 * q),
        sp.sqrt(mu * p) * (q / p) ** 2 + sq * z * Dn / q,
    ]


def gauss_keplerian(kep, mu, D):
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
    """
    a, e, i, raan, argp, nu = kep
    Dr, Dt, Dn = D
    p = a * (1 - e ** 2)
    h = sp.sqrt(mu * p)
    r = p / (1 + e * sp.cos(nu))
    u = argp + nu
    return [
        2 * a ** 2 / h * (e * sp.sin(nu) * Dr + p / r * Dt),
        (p * sp.sin(nu) * Dr + ((p + r) * sp.cos(nu) + r * e) * Dt) / h,
        r * sp.cos(u) * Dn / h,
        r * sp.sin(u) * Dn / (h * sp.sin(i)),
        (-p * sp.cos(nu) * Dr + (p + r) * sp.sin(nu) * Dt) / (h * e)
        - r * sp.sin(u) * sp.cos(i) * Dn / (h * sp.sin(i)),
        h / r ** 2 + (p * sp.cos(nu) * Dr - (p + r) * sp.sin(nu) * Dt) / (h * e),
    ]
