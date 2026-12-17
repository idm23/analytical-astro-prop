"""The potential and its exact derivatives in NumPy, by the normalized Cunningham recursion.

The formulas are in :mod:`analytical_astro_prop.gravity`.
"""

import itertools
import math
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from analytical_astro_prop.harmonics.field import Field
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray

#: A pair of coefficient arrays (``C, S``, or a derivative's two tables).
Pair: TypeAlias = tuple[FloatArray, FloatArray]


def derivative(a_nm: FloatArray, b_nm: FloatArray, axis: int, radius: float) -> tuple[FloatArray, FloatArray]:
    """The coefficients of a harmonic sum's derivative along one axis.

    The sum is ``sum A_nm V_nm + B_nm W_nm`` with normalized ``V, W``.

    Parameters
    ----------
    a_nm : FloatArray
        Coefficients of the ``V_nm``.
    b_nm : FloatArray
        Coefficients of the ``W_nm``.
    axis : int
        0, 1 or 2 for x, y or z.
    radius : float
        Reference radius, km.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The derivative's two arrays, one degree larger.
    """
    nmax = a_nm.shape[0] - 1
    a_next, b_next = np.zeros((nmax + 2, nmax + 2)), np.zeros((nmax + 2, nmax + 2))
    for n in range(nmax + 1):
        for m in range(n + 1):
            a, b = a_nm[n, m], b_nm[n, m] if m else 0.0
            if a == 0.0 and b == 0.0:
                continue
            if axis == 2:
                f = -(n - m + 1) * math.sqrt((2 * n + 1) * (n + m + 1) / ((2 * n + 3) * (n - m + 1)))
                a_next[n + 1, m] += f * a
                b_next[n + 1, m] += f * b
                continue
            km, kp = (2.0 if m else 1.0), 2.0
            up = math.sqrt(km / kp * (2 * n + 1) * (n + m + 1) * (n + m + 2) / (2 * n + 3))
            if m == 0:
                # dV_n0/dx = -V_n+1,1 ;  dV_n0/dy = -W_n+1,1   (W_n0 = 0)
                if axis == 0:
                    a_next[n + 1, 1] += -up * a
                else:
                    b_next[n + 1, 1] += -up * a
                continue
            kd = 2.0 if m > 1 else 1.0
            down = math.sqrt(km / kd * (2 * n + 1) * (n - m + 2) * (n - m + 1) / (2 * n + 3))
            if axis == 0:
                # dV/dx = (-V_n+1,m+1 + f V_n+1,m-1)/2,  dW/dx = (-W_n+1,m+1 + f W_n+1,m-1)/2
                a_next[n + 1, m + 1] += -0.5 * up * a
                a_next[n + 1, m - 1] += 0.5 * down * a
                b_next[n + 1, m + 1] += -0.5 * up * b
                b_next[n + 1, m - 1] += 0.5 * down * b
            else:
                # dV/dy = (-W_n+1,m+1 - f W_n+1,m-1)/2,  dW/dy = (V_n+1,m+1 + f V_n+1,m-1)/2
                b_next[n + 1, m + 1] += -0.5 * up * a
                b_next[n + 1, m - 1] += -0.5 * down * a
                a_next[n + 1, m + 1] += 0.5 * up * b
                a_next[n + 1, m - 1] += 0.5 * down * b
    b_next[:, 0] = 0.0
    return a_next / radius, b_next / radius


HESSIAN = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
THIRD = tuple((i, j, k) for i in range(3) for j in range(i, 3) for k in range(j, 3))


def derivative_tables(c_nm: FloatArray, s_nm: FloatArray, mu: float,
                      radius: float) -> tuple[list[Pair], list[Pair], list[Pair]]:
    """The coefficients of the acceleration, the Hessian and the third derivatives, with ``mu / R`` folded in.

    Parameters
    ----------
    c_nm : FloatArray
        The field's ``C_nm``.
    s_nm : FloatArray
        The field's ``S_nm``.
    mu : float
        Gravitational parameter, km^3/s^2.
    radius : float
        Reference radius, km.

    Returns
    -------
    tuple[list[Pair], list[Pair], list[Pair]]
        The acceleration's x, y, z (degree N + 1), the Hessian's entries in the order of :data:`HESSIAN` (degree N + 2)
        and the third derivatives in that of :data:`THIRD` (degree N + 3).
    """
    k = mu / radius
    first = [derivative(k * c_nm, k * s_nm, axis, radius) for axis in range(3)]
    second = [derivative(*first[i], j, radius) for i, j in HESSIAN]
    third = [derivative(*second[HESSIAN.index((i, j))], k, radius) for i, j, k in THIRD]
    return first, second, third


# ------------------------------------------------------------------ evaluation


def recursion(lmax: int) -> tuple[FloatArray, FloatArray, FloatArray]:
    """The normalized Cunningham recursion's constants.

    Parameters
    ----------
    lmax : int
        Highest degree.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray]
        ``a_nm``, ``b_nm`` and the diagonal's ``c_m``.
    """
    a, b, c = np.zeros((lmax + 1, lmax + 1)), np.zeros((lmax + 1, lmax + 1)), np.zeros(lmax + 1)
    for m in range(lmax + 1):
        if m:
            c[m] = math.sqrt(3.0) if m == 1 else math.sqrt((2 * m + 1) / (2 * m))
        for n in range(m + 1, lmax + 1):
            a[n, m] = math.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
            if n - m > 1:
                b[n, m] = math.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) /
                                    ((2 * n - 3) * (n - m) * (n + m)))
    return a, b, c


def vw(x: npt.ArrayLike, y: npt.ArrayLike, z: npt.ArrayLike, radius: float, lmax: int) -> tuple[FloatArray, FloatArray]:
    """The normalized ``V_nm`` and ``W_nm`` at one or many points.

    Parameters
    ----------
    x : npt.ArrayLike
        Body-fixed x, km.
    y : npt.ArrayLike
        Body-fixed y, km.
    z : npt.ArrayLike
        Body-fixed z, km.
    radius : float
        Reference radius, km.
    lmax : int
        Highest degree.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The two arrays, degree and order first, then the points' shape.
    """
    x, y, z = (np.asarray(q, dtype=float) for q in (x, y, z))
    a, b, c = recursion(lmax)
    r2 = x * x + y * y + z * z
    rho = radius / r2
    xr, yr, zr, rr = x * rho, y * rho, z * rho, radius * rho
    v_nm = np.zeros((lmax + 1, lmax + 1, *x.shape))
    w_nm = np.zeros_like(v_nm)
    v_nm[0, 0] = radius / np.sqrt(r2)
    for m in range(lmax + 1):
        if m:
            v_nm[m, m] = c[m] * (xr * v_nm[m - 1, m - 1] - yr * w_nm[m - 1, m - 1])
            w_nm[m, m] = c[m] * (xr * w_nm[m - 1, m - 1] + yr * v_nm[m - 1, m - 1])
        for n in range(m + 1, lmax + 1):
            v_nm[n, m] = a[n, m] * zr * v_nm[n - 1, m]
            w_nm[n, m] = a[n, m] * zr * w_nm[n - 1, m]
            if n - m > 1:
                v_nm[n, m] -= b[n, m] * rr * v_nm[n - 2, m]
                w_nm[n, m] -= b[n, m] * rr * w_nm[n - 2, m]
    return v_nm, w_nm


def harmonic_sum(a_nm: FloatArray, b_nm: FloatArray, v_nm: FloatArray, w_nm: FloatArray) -> FloatArray:
    """``sum A_nm V_nm + B_nm W_nm``.

    Parameters
    ----------
    a_nm : FloatArray
        Coefficients of the ``V_nm``.
    b_nm : FloatArray
        Coefficients of the ``W_nm``.
    v_nm : FloatArray
        The functions ``V_nm``.
    w_nm : FloatArray
        The functions ``W_nm``.

    Returns
    -------
    FloatArray
        The sum, of the points' shape.
    """
    lmax = a_nm.shape[0]
    return (np.tensordot(a_nm, v_nm[:lmax, :lmax], axes=([0, 1], [0, 1])) +
            np.tensordot(b_nm, w_nm[:lmax, :lmax], axes=([0, 1], [0, 1])))


def _xyz(r: npt.ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    x, y, z = np.asarray(r, dtype=float)
    return x, y, z


def potential(field: Field, r: npt.ArrayLike, epoch: Epoch | None = None) -> FloatArray:
    """The potential at a position.

    Parameters
    ----------
    field : Field
        The gravity field.
    r : npt.ArrayLike
        Body-fixed position, km.
    epoch : Epoch | None, default None
        The instant, for time-dependent terms; None for the static part alone.

    Returns
    -------
    FloatArray
        The potential, km^2/s^2.
    """
    c_nm, s_nm = field.coefficients(epoch)
    v_nm, w_nm = vw(*_xyz(r), field.radius, field.degree)
    return field.mu / field.radius * harmonic_sum(c_nm, s_nm, v_nm, w_nm)


def acceleration(field: Field, r: npt.ArrayLike, epoch: Epoch | None = None) -> FloatArray:
    """The body-fixed acceleration at a position, for checks of the compiled one.

    Parameters
    ----------
    field : Field
        The gravity field.
    r : npt.ArrayLike
        Body-fixed position, km.
    epoch : Epoch | None, default None
        The instant, for time-dependent terms; None for the static part alone.

    Returns
    -------
    FloatArray
        Acceleration, km/s^2.
    """
    c_nm, s_nm = field.coefficients(epoch)
    first, _, _ = derivative_tables(c_nm, s_nm, field.mu, field.radius)
    v_nm, w_nm = vw(*_xyz(r), field.radius, field.degree + 1)
    return np.array([harmonic_sum(A, B, v_nm, w_nm) for A, B in first])


def hessian(field: Field, r: npt.ArrayLike, epoch: Epoch | None = None) -> FloatArray:
    """The body-fixed gravity gradient at a position.

    Parameters
    ----------
    field : Field
        The gravity field.
    r : npt.ArrayLike
        Body-fixed position, km.
    epoch : Epoch | None, default None
        The instant, for time-dependent terms; None for the static part alone.

    Returns
    -------
    FloatArray
        The 3 x 3 matrix, 1/s^2.
    """
    c_nm, s_nm = field.coefficients(epoch)
    _, second, _ = derivative_tables(c_nm, s_nm, field.mu, field.radius)
    v_nm, w_nm = vw(*_xyz(r), field.radius, field.degree + 2)
    h = [harmonic_sum(A, B, v_nm, w_nm) for A, B in second]
    return np.array([[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]])


def third(field: Field, r: npt.ArrayLike, epoch: Epoch | None = None) -> FloatArray:
    """The potential's third derivatives: the gravity gradient's derivative along its last index.

    Parameters
    ----------
    field : Field
        The gravity field.
    r : npt.ArrayLike
        Body-fixed position, km.
    epoch : Epoch | None, default None
        The instant, for time-dependent terms; None for the static part alone.

    Returns
    -------
    FloatArray
        The 3 x 3 x 3 array, 1/(km s^2).
    """
    c_nm, s_nm = field.coefficients(epoch)
    _, _, tables = derivative_tables(c_nm, s_nm, field.mu, field.radius)
    v_nm, w_nm = vw(*_xyz(r), field.radius, field.degree + 3)
    out = np.zeros((3, 3, 3))
    for idx, (a_nm, b_nm) in zip(THIRD, tables, strict=True):
        value = harmonic_sum(a_nm, b_nm, v_nm, w_nm)
        for i, j, k in set(itertools.permutations(idx)):
            out[i, j, k] = value
    return out
