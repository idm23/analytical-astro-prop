"""Gravity fields: spherical harmonics, their files, and their exact derivatives.

A :class:`Field` holds fully normalized coefficients ``C_nm, S_nm`` with the body's
``mu`` and reference ``radius`` (km), and optional time-dependent terms (secular
trends and periodic terms, as in EIGEN-6S, possibly valid over spans of time, as
in ICGEM 2.0 files). :func:`read` reads the ICGEM, SHM, EGM, SHA and GRGS formats,
gzip or Unix-compress (``.Z``) compressed or not, as Orekit's readers do.

The potential is evaluated with the normalized Cunningham recursion, in
Cartesian coordinates of the body-fixed frame:

    U = (mu / R) sum_nm (C_nm V_nm + S_nm W_nm)

    V_00 = R / r
    V_mm = c_m (x R / r^2 V_m-1,m-1 - y R / r^2 W_m-1,m-1)       (W likewise)
    V_nm = a_nm z R / r^2 V_n-1,m - b_nm R^2 / r^2 V_n-2,m

which has no singularity at the poles. Its derivatives are sums of the same kind
one degree up: ``dV_nm/dz`` is a multiple of ``V_n+1,m``, and ``dV_nm/dx``,
``dV_nm/dy`` combine ``V_n+1,m+1`` and ``V_n+1,m-1`` (Cunningham 1970; Montenbruck
& Gill eq. 3.33, here normalized). So the acceleration is a sum over degree
``N + 1`` and its Jacobian a sum over ``N + 2``, each with coefficients that are
fixed linear maps of ``C, S`` (:func:`derivative`): exact, with one recursion for
all of them. A :class:`GravityField` force compiles this into C behind
``hybrid_variational_compiler`` externs, so that the propagator's Jacobian and
state transition matrix use the exact Hessian of the potential.
"""

import bz2
import functools
import gzip
import hashlib
import itertools
import math
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import hybrid_variational_compiler as hvc
from analytical_astro_prop import data
from analytical_astro_prop.timescales import DAY, TT_MINUS_TAI, Epoch, _days_from_civil

JULIAN_YEAR = 365.25 * DAY


# ------------------------------------------------------------------ the field


@dataclass(frozen=True)
class TimeTerm:
    """A time-dependent part of the coefficients: ``kind`` ``"const"`` (a piece valid
    over its span), ``"trend"`` (times the Julian years since ``reference``),
    ``"cos"`` or ``"sin"`` (of ``2 pi (t - reference) / period``, ``period`` in
    seconds). ``start`` and ``end`` (Epochs, or None) bound where it applies."""

    kind: str
    reference: Epoch
    C: np.ndarray
    S: np.ndarray
    period: float = None
    start: Epoch = None
    end: Epoch = None

    @property
    def degree(self):
        return self.C.shape[0] - 1

    def factor(self, epoch):
        """The term's multiplier at ``epoch``."""
        if (self.start is not None and epoch < self.start) or (self.end is not None and not epoch < self.end):
            return 0.0
        dt = epoch - self.reference
        if self.kind == "const":
            return 1.0
        if self.kind == "trend":
            return dt / JULIAN_YEAR
        w = 2 * math.pi / self.period
        return math.cos(w * dt) if self.kind == "cos" else math.sin(w * dt)


@dataclass(frozen=True)
class Field:
    """Spherical harmonics: ``mu`` (km^3/s^2), ``radius`` (km), fully normalized ``C``
    and ``S`` ((N+1) x (N+1), lower triangular), ``terms`` (:class:`TimeTerm`),
    ``tide_system`` (``"tide_free"``, ``"zero_tide"`` or ``"unknown"``)."""

    mu: float
    radius: float
    C: np.ndarray
    S: np.ndarray
    terms: tuple = ()
    tide_system: str = "unknown"
    name: str = ""

    @property
    def degree(self):
        return self.C.shape[0] - 1

    def truncated(self, degree, order=None):
        """The field to ``degree`` and ``order`` (default: the degree)."""
        order = degree if order is None else order
        return replace(self, C=_truncate(self.C, degree, order), S=_truncate(self.S, degree, order),
                       terms=tuple(replace(t, C=_truncate(t.C, degree, order),
                                           S=_truncate(t.S, degree, order))
                                   for t in self.terms if not _empty(_truncate(t.C, degree, order),
                                                                     _truncate(t.S, degree, order))))

    def coefficients(self, epoch=None):
        """``(C, S)`` at ``epoch`` (the static part if None)."""
        C, S = self.C.copy(), self.S.copy()
        if epoch is None:
            return C, S
        for t in self.terms:
            f = t.factor(epoch)
            if f:
                d = t.degree + 1
                C[:d, :d] += f * t.C
                S[:d, :d] += f * t.S
        return C, S

    def breakpoints(self):
        """The instants where a term starts or stops (its coefficients jump there)."""
        out = set()
        for t in self.terms:
            for e in (t.start, t.end):
                if e is not None:
                    out.add(e)
        return sorted(out)


def _truncate(A, degree, order):
    n = min(degree, A.shape[0] - 1)
    out = np.zeros((n + 1, n + 1))
    for k in range(n + 1):
        mm = min(k, order)
        out[k, :mm + 1] = A[k, :mm + 1]
    return out


def _empty(C, S):
    return not (np.any(C) or np.any(S))


def _norm_factor(n, m):
    """``N_nm`` with ``C_unnormalized = N_nm C_normalized``, by a product (no factorials)."""
    f = (2.0 if m else 1.0) * (2 * n + 1)
    for k in range(n - m + 1, n + m + 1):
        f /= k
    return math.sqrt(f)


# ------------------------------------------------------------------ derivatives


def derivative(A, B, axis, radius):
    """The coefficients of ``d/d axis`` of ``sum A_nm V_nm + B_nm W_nm`` (normalized
    ``V, W``; ``axis`` 0, 1 or 2 for x, y, z; lengths in units of ``radius``): arrays of
    one degree more."""
    N = A.shape[0] - 1
    A2, B2 = np.zeros((N + 2, N + 2)), np.zeros((N + 2, N + 2))
    for n in range(N + 1):
        for m in range(n + 1):
            a, b = A[n, m], B[n, m] if m else 0.0
            if a == 0.0 and b == 0.0:
                continue
            if axis == 2:
                f = -(n - m + 1) * math.sqrt((2 * n + 1) * (n + m + 1) / ((2 * n + 3) * (n - m + 1)))
                A2[n + 1, m] += f * a
                B2[n + 1, m] += f * b
                continue
            km, kp = (2.0 if m else 1.0), 2.0
            up = math.sqrt(km / kp * (2 * n + 1) * (n + m + 1) * (n + m + 2) / (2 * n + 3))
            if m == 0:
                # dV_n0/dx = -V_n+1,1 ;  dV_n0/dy = -W_n+1,1   (W_n0 = 0)
                if axis == 0:
                    A2[n + 1, 1] += -up * a
                else:
                    B2[n + 1, 1] += -up * a
                continue
            kd = 2.0 if m > 1 else 1.0
            down = math.sqrt(km / kd * (2 * n + 1) * (n - m + 2) * (n - m + 1) / (2 * n + 3))
            if axis == 0:
                # dV/dx = (-V_n+1,m+1 + f V_n+1,m-1)/2,  dW/dx = (-W_n+1,m+1 + f W_n+1,m-1)/2
                A2[n + 1, m + 1] += -0.5 * up * a
                A2[n + 1, m - 1] += 0.5 * down * a
                B2[n + 1, m + 1] += -0.5 * up * b
                B2[n + 1, m - 1] += 0.5 * down * b
            else:
                # dV/dy = (-W_n+1,m+1 - f W_n+1,m-1)/2,  dW/dy = (V_n+1,m+1 + f V_n+1,m-1)/2
                B2[n + 1, m + 1] += -0.5 * up * a
                B2[n + 1, m - 1] += -0.5 * down * a
                A2[n + 1, m + 1] += 0.5 * up * b
                A2[n + 1, m - 1] += 0.5 * down * b
    B2[:, 0] = 0.0
    return A2 / radius, B2 / radius


HESSIAN = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
THIRD = tuple((i, j, k) for i in range(3) for j in range(i, 3) for k in range(j, 3))


def derivative_tables(C, S, mu, radius):
    """``[(A, B)]`` for the acceleration's x, y, z (degree N + 1), the Hessian's
    xx, xy, xz, yy, yz, zz (degree N + 2) and the potential's third derivatives
    (degree N + 3, as :data:`THIRD`), with ``mu / R`` folded in."""
    k = mu / radius
    first = [derivative(k * C, k * S, axis, radius) for axis in range(3)]
    second = [derivative(*first[i], j, radius) for i, j in HESSIAN]
    third = [derivative(*second[HESSIAN.index((i, j))], k, radius) for i, j, k in THIRD]
    return first, second, third


# ------------------------------------------------------------------ evaluation


def recursion(L):
    """``(a, b, c)``: the recursion's constants ``a_nm, b_nm`` ((L+1) x (L+1)) and the
    diagonal's ``c_m``."""
    a, b, c = np.zeros((L + 1, L + 1)), np.zeros((L + 1, L + 1)), np.zeros(L + 1)
    for m in range(L + 1):
        if m:
            c[m] = math.sqrt(3.0) if m == 1 else math.sqrt((2 * m + 1) / (2 * m))
        for n in range(m + 1, L + 1):
            a[n, m] = math.sqrt((2 * n - 1) * (2 * n + 1) / ((n - m) * (n + m)))
            if n - m > 1:
                b[n, m] = math.sqrt((2 * n + 1) * (n + m - 1) * (n - m - 1) /
                                    ((2 * n - 3) * (n - m) * (n + m)))
    return a, b, c


def vw(x, y, z, radius, L):
    """Normalized ``V_nm, W_nm`` to degree ``L`` at ``(x, y, z)`` (NumPy; arrays or numbers)."""
    x, y, z = (np.asarray(q, dtype=float) for q in (x, y, z))
    a, b, c = recursion(L)
    r2 = x * x + y * y + z * z
    rho = radius / r2
    xr, yr, zr, rr = x * rho, y * rho, z * rho, radius * rho
    V = np.zeros((L + 1, L + 1) + x.shape)
    W = np.zeros_like(V)
    V[0, 0] = radius / np.sqrt(r2)
    for m in range(L + 1):
        if m:
            V[m, m] = c[m] * (xr * V[m - 1, m - 1] - yr * W[m - 1, m - 1])
            W[m, m] = c[m] * (xr * W[m - 1, m - 1] + yr * V[m - 1, m - 1])
        for n in range(m + 1, L + 1):
            V[n, m] = a[n, m] * zr * V[n - 1, m]
            W[n, m] = a[n, m] * zr * W[n - 1, m]
            if n - m > 1:
                V[n, m] -= b[n, m] * rr * V[n - 2, m]
                W[n, m] -= b[n, m] * rr * W[n - 2, m]
    return V, W


def harmonic_sum(A, B, V, W):
    """``sum A_nm V_nm + B_nm W_nm``."""
    L = A.shape[0]
    return (np.tensordot(A, V[:L, :L], axes=([0, 1], [0, 1])) +
            np.tensordot(B, W[:L, :L], axes=([0, 1], [0, 1])))


def potential(field, r, epoch=None):
    """The potential at the body-fixed position ``r`` (km), NumPy."""
    C, S = field.coefficients(epoch)
    V, W = vw(*r, field.radius, field.degree)
    return field.mu / field.radius * harmonic_sum(C, S, V, W)


def acceleration(field, r, epoch=None):
    """The body-fixed acceleration (km/s^2) at ``r``, NumPy (for checks)."""
    C, S = field.coefficients(epoch)
    first, _, _ = derivative_tables(C, S, field.mu, field.radius)
    V, W = vw(*r, field.radius, field.degree + 1)
    return np.array([harmonic_sum(A, B, V, W) for A, B in first])


def hessian(field, r, epoch=None):
    """The body-fixed gravity gradient (3 x 3, 1/s^2) at ``r``, NumPy."""
    C, S = field.coefficients(epoch)
    _, second, _ = derivative_tables(C, S, field.mu, field.radius)
    V, W = vw(*r, field.radius, field.degree + 2)
    h = [harmonic_sum(A, B, V, W) for A, B in second]
    return np.array([[h[0], h[1], h[2]], [h[1], h[3], h[4]], [h[2], h[4], h[5]]])


def third(field, r, epoch=None):
    """The potential's third derivatives (3 x 3 x 3, the gravity gradient's derivative
    along its last index, 1/(km s^2)) at the body-fixed ``r``, NumPy."""
    C, S = field.coefficients(epoch)
    _, _, tables = derivative_tables(C, S, field.mu, field.radius)
    V, W = vw(*r, field.radius, field.degree + 3)
    out = np.zeros((3, 3, 3))
    for idx, (A, B) in zip(THIRD, tables):
        value = harmonic_sum(A, B, V, W)
        for i, j, k in set(itertools.permutations(idx)):
            out[i, j, k] = value
    return out


# ------------------------------------------------------------------ files


def _open_bytes(source):
    """The bytes of a path (decompressed by its magic number: gzip, Unix compress,
    bzip2) or of bytes given directly."""
    raw = Path(source).read_bytes() if not isinstance(source, (bytes, bytearray)) else bytes(source)
    if raw[:2] == b"\x1f\x8b":
        return gzip.decompress(raw)
    if raw[:2] == b"\x1f\x9d":
        return unix_decompress(raw)
    if raw[:3] == b"BZh":
        return bz2.decompress(raw)
    return raw


def unix_decompress(raw):
    """Decompress Unix ``compress`` (``.Z``, LZW) data."""
    if raw[:2] != b"\x1f\x9d":
        raise ValueError("not Unix-compressed data")
    flags = raw[2]
    max_bits, block = flags & 0x1F, bool(flags & 0x80)
    out = bytearray()
    table = [bytes([i]) for i in range(256)]
    if block:
        table.append(b"")                       # 256: CLEAR
    bits, prev = 9, None
    data_bits = raw[3:]
    pos, nbits_total = 0, len(data_bits) * 8
    group_start = 0
    while True:
        # codes are read in groups of 8 of the current width; a width change or a
        # CLEAR skips to the end of the group.
        if pos + bits > nbits_total:
            break
        byte, off = divmod(pos, 8)
        chunk = int.from_bytes(data_bits[byte:byte + 4].ljust(4, b"\0"), "little")
        code = (chunk >> off) & ((1 << bits) - 1)
        pos += bits
        if block and code == 256:
            group = bits * 8
            pos = group_start + ((pos - group_start + group - 1) // group) * group
            group_start = pos
            table = table[:257]
            bits, prev = 9, None
            continue
        if prev is None:
            entry = table[code]
        elif code < len(table):
            entry = table[code]
            table.append(prev + entry[:1])
        elif code == len(table):
            entry = prev + prev[:1]
            table.append(entry)
        else:
            raise ValueError("corrupt Unix-compressed data")
        out += entry
        prev = entry
        if len(table) >= (1 << bits) and bits < max_bits:
            group = bits * 8
            pos = group_start + ((pos - group_start + group - 1) // group) * group
            group_start = pos
            bits += 1
    return bytes(out)


def _num(s):
    return float(s.replace("D", "E").replace("d", "e"))


def _date(field):
    """An ICGEM date ``yyyymmdd[.hhmm]``: 12:00 TT without a time, as Orekit reads it."""
    y, mo, d = int(field[0:4]), int(field[4:6]), int(field[6:8])
    sec = 43200.0
    if len(field) > 8:
        sec = int(field[9:11]) * 3600 + int(field[11:13]) * 60
    return _tt(y, mo, d, sec)


def _tt(y, mo, d, sec=43200.0):
    return Epoch.tai(_days_from_civil(y, mo, d), sec - TT_MINUS_TAI)


class _Coeffs:
    def __init__(self):
        self.C, self.S = {}, {}

    def set(self, n, m, c, s):
        self.C[n, m], self.S[n, m] = c, s

    def arrays(self, degree=None):
        N = max((n for n, _ in self.C), default=0) if degree is None else degree
        C, S = np.zeros((N + 1, N + 1)), np.zeros((N + 1, N + 1))
        for (n, m), v in self.C.items():
            if n <= N:
                C[n, m] = v
                S[n, m] = self.S[n, m]
        return C, S


def _normalize(C, S):
    for n in range(C.shape[0]):
        for m in range(n + 1):
            f = _norm_factor(n, m)
            C[n, m] /= f
            S[n, m] /= f
    return C, S


_ICGEM_ERRORS = {"no": 0, "calibrated": 2, "formal": 2, "calibrated_and_formal": 4}
_PERIODIC = {"acos": "cos", "asin": "sin"}


def _icgem(text, name):
    head, mu, ae, tide, normalized, version, degree, nerr = True, None, None, "unknown", True, 1.0, None, 0
    static = _Coeffs()
    ref = None                 # format 1.0: the one reference date (gfct lines)
    groups = {}                # (kind, period, t0, t1) -> _Coeffs
    for line in text.splitlines():
        tab = line.split()
        if not tab:
            continue
        if head:
            key = tab[0]
            if key == "format" and len(tab) > 1:
                version = float(re.sub(r"[^0-9.]", "", tab[1]) or 1.0)
            elif key.endswith("gravity_constant"):
                mu = _num(tab[1])
            elif key == "radius":
                ae = _num(tab[1])
            elif key == "max_degree":
                degree = int(tab[1])
            elif key == "tide_system":
                tide = tab[1]
            elif key == "norm":
                normalized = tab[1] != "unnormalized"
            elif key == "errors":
                nerr = _ICGEM_ERRORS[tab[1].lower()]
            elif key == "end_of_head":
                head = False
            continue
        kind = tab[0]
        if kind not in ("gfc", "gfct", "trnd", "dot", "acos", "asin") or len(tab) < 5:
            continue
        n, m, c, s = int(tab[1]), int(tab[2]), _num(tab[3]), _num(tab[4])
        rest = tab[5 + nerr:]
        if kind == "gfc":
            static.set(n, m, c, s)
        elif version < 2.0:
            if kind == "gfct":
                static.set(n, m, c, s)
                ref = _date(rest[0])
            elif kind in ("trnd", "dot"):
                groups.setdefault(("trend", None, None, None), _Coeffs()).set(n, m, c, s)
            else:
                period = float(rest[0]) * JULIAN_YEAR
                groups.setdefault((_PERIODIC[kind], period, None, None), _Coeffs()).set(n, m, c, s)
        else:
            t0, t1 = _date(rest[0]), _date(rest[1])
            if kind == "gfct":
                groups.setdefault(("const", None, t0, t1), _Coeffs()).set(n, m, c, s)
            elif kind in ("trnd", "dot"):
                groups.setdefault(("trend", None, t0, t1), _Coeffs()).set(n, m, c, s)
            else:
                period = float(rest[2]) * JULIAN_YEAR
                groups.setdefault((_PERIODIC[kind], period, t0, t1), _Coeffs()).set(n, m, c, s)
    C, S = static.arrays(degree)
    if not normalized:
        C, S = _normalize(C, S)
    terms = []
    for (kind, period, t0, t1), co in groups.items():
        tC, tS = co.arrays()
        if not normalized:
            tC, tS = _normalize(tC, tS)
        terms.append(TimeTerm(kind, ref if t0 is None else t0, tC, tS, period, t0, t1))
    if C[0, 0] == 0.0:
        C[0, 0] = 1.0
    return Field(mu * 1e-9, ae * 1e-3, C, S, tuple(terms), tide, name)


def _shm(text, name):
    lines = text.splitlines()
    mu = ae = None
    normalized, tide, ref = False, "unknown", None
    static, dot = _Coeffs(), _Coeffs()
    degree = None
    for line in lines[1:]:
        if len(line) < 6:
            continue
        tab = line.split()
        if tab[0] == "EARTH":
            mu, ae = _num(tab[1]), _num(tab[2])
        elif tab[0] == "SHM":
            degree = int(tab[1])
            low = line.lower()
            normalized = "fully normalized" in low
            tide = "tide_free" if "exclusive permanent tide" in low else "unknown"
        elif line[:6] == "GRCOEF" or tab[0] in ("GRCOF2", "GRDOTA"):
            n, m = int(tab[1]), int(tab[2])
            if tab[0] == "GRDOTA":
                dot.set(n, m, _num(tab[3]), _num(tab[4]))
                ref = _tt(int(tab[7][0:4]), int(tab[7][4:6]), int(tab[7][6:8]))
            else:
                static.set(n, m, _num(tab[3]), _num(tab[4]))
    return _with_dot(mu, ae, static, dot, ref, degree, normalized, tide, name)


def _with_dot(mu, ae, static, dot, ref, degree, normalized, tide, name):
    C, S = static.arrays(degree)
    if not normalized:
        C, S = _normalize(C, S)
    if C[0, 0] == 0.0:
        C[0, 0] = 1.0
    terms = ()
    if dot.C:
        dC, dS = dot.arrays()
        if not normalized:
            dC, dS = _normalize(dC, dS)
        terms = (TimeTerm("trend", ref, dC, dS),)
    return Field(mu * 1e-9, ae * 1e-3, C, S, terms, tide, name)


_REAL = r"[-+]?\d?\.\d+[eEdD][-+]\d\d"


def _grgs(text, name):
    lines = text.splitlines()
    m3 = re.match(rf"^\s*({_REAL})\s*({_REAL})\s*({_REAL})\s*({_REAL})\s*$", lines[2])
    ae, mu = _num(m3.group(1)), _num(m3.group(3))
    year = int(re.match(r"^\s*REFERENCE\s+DATE\s+:\s+(\d+)\.0+\s*$", lines[3]).group(1))
    degree = int(re.match(r"^\s*MAXIMAL\s+DEGREE\s+:\s+(\d+)\s.*$", lines[4]).group(1))
    static, dot = _Coeffs(), _Coeffs()
    pat = re.compile(rf"^([ 0-9]{{3}})([ 0-9]{{3}})( {{3}}|DOT)\s*({_REAL})\s*({_REAL})\s*({_REAL})\s*({_REAL})(\s+[0-9]+)?\s*$")
    for line in lines[6:]:
        mm = pat.match(line)
        if not mm:
            raise ValueError(f"{name}: unexpected GRGS line {line!r}")
        n, m = int(mm.group(1)), int(mm.group(2))
        target = dot if mm.group(3).strip() == "DOT" else static
        target.set(n, m, _num(mm.group(4)), _num(mm.group(5)))
    return _with_dot(mu, ae, static, dot, _tt(year, 1, 1), degree, True, "unknown", name)


def _egm(text, name, wgs84=False):
    mu, ae = (3.986004418e14, 6378137.0) if wgs84 else (3.986004415e14, 6378136.3)
    low = name.lower()
    tide = ("zero_tide" if "zerotide" in low else "tide_free" if "tidefree" in low
            else "zero_tide" if "2008" in low else "tide_free")
    co = _Coeffs()
    for line in text.splitlines():
        if len(line) < 15:
            continue
        tab = line.split()
        if len(tab) != 6:
            break
        co.set(int(tab[0]), int(tab[1]), _num(tab[2]), _num(tab[3]))
    C, S = co.arrays()
    if C[0, 0] == 0.0:
        C[0, 0] = 1.0
    return Field(mu * 1e-9, ae * 1e-3, C, S, (), tide, name)


def _sha(text, name):
    lines = text.splitlines()
    h = lines[0].split()
    mu, ae, degree = _num(h[0]), _num(h[1]), int(h[2])
    co = _Coeffs()
    co.set(0, 0, 1.0, 0.0)
    for line in lines[1:]:
        tab = line.split()
        if tab:
            co.set(int(tab[0]), int(tab[1]), _num(tab[2]), _num(tab[3]))
    C, S = co.arrays(degree)
    return Field(mu * 1e-9, ae * 1e-3, C, S, (), "unknown", name)


def read(source, name=None, fmt=None):
    """A :class:`Field` from a gravity field file (a path, or bytes with ``name``):
    ICGEM, SHM, EGM, SHA or GRGS (``fmt``, or guessed from the content), possibly
    gzip, bzip2 or Unix-compress compressed."""
    name = name or Path(source).name
    text = _open_bytes(source).decode("utf-8", errors="replace")
    head = text[:4000]
    if fmt is None:
        if "end_of_head" in head:
            fmt = "icgem"
        elif head.startswith("FIRST ") and head.splitlines()[0][49:56] == "SHM    ":
            fmt = "shm"
        elif re.match(r"^\s*FIELD - ", head):
            fmt = "grgs"
        elif re.match(rf"^\s*{_REAL}\s+{_REAL}\s+\d+\s+\d+\s*$", head.splitlines()[0]):
            fmt = "sha"
        else:
            fmt = "egm"
    return {"icgem": _icgem, "shm": _shm, "grgs": _grgs, "egm": _egm, "sha": _sha}[fmt](text, name)


def eigen6s(degree=None, order=None):
    """EIGEN-6S (degree 240, time variable to 50) from the data directory, truncated."""
    f = read(data.path("Potential", "eigen-6s.gfc"))
    return f if degree is None else f.truncated(degree, order)


# ------------------------------------------------------------------ compiled evaluation


def _layout(L):
    """The offset of column ``m`` in an (m outer, n inner) flattening to degree ``L``."""
    return [m * (L + 1) - m * (m - 1) // 2 for m in range(L + 2)]


def _flat(A, L):
    """``A`` (any size) flattened over m outer, n = m..L inner, zero-padded."""
    out = []
    for m in range(L + 1):
        for n in range(m, L + 1):
            out.append(A[n, m] if n < A.shape[0] and m < A.shape[1] else 0.0)
    return out


def _c_array(name, values, ctype="double"):
    body = ",".join(repr(float(v)) if ctype == "double" else str(int(v)) for v in values)
    return f"static const {ctype} {name}[{max(len(values), 1)}] = {{{body or '0'}}};"


# The outputs of one coefficient set: the acceleration (3), the Hessian (6) and the third
# derivatives (10), each summed to the degree its level needs (1, 2 or 3).
_OUTPUTS = 3 + len(HESSIAN) + len(THIRD)


def _level(j):
    return 1 if j < 3 else 2 if j < 3 + len(HESSIAN) else 3


class _Evaluator:
    """C (and NumPy) for the acceleration, Hessian and third derivatives of several
    coefficient sets (a static field and its time terms) at one body-fixed position,
    with one recursion and a per-thread memo of the last position and level."""

    def __init__(self, coefficient_sets, mu, radius):
        self.sets = [(np.asarray(C, float), np.asarray(S, float)) for C, S in coefficient_sets]
        self.mu, self.radius = mu, radius
        self.tables = [derivative_tables(C, S, mu, radius) for C, S in self.sets]
        h = hashlib.sha1(repr((mu, radius)).encode())
        for C, S in self.sets:
            h.update(C.tobytes())
            h.update(S.tobytes())
        self.prefix = f"aapg_{h.hexdigest()[:12]}_"
        self._source = None
        self.externs = self._externs()

    def c_source(self):
        if self._source is not None:
            return self._source
        P = self.prefix
        degrees = [C.shape[0] - 1 for C, _ in self.sets]
        Ls = [n + 3 for n in degrees]
        LR = max(Ls)
        a, b, c = recursion(LR)
        parts = ["#include <math.h>",
                 "#if defined(_MSC_VER)\n#define AAPG_TLS __declspec(thread)\n#else\n"
                 "#define AAPG_TLS _Thread_local\n#endif",
                 _c_array(f"{P}ra", _flat(a, LR)), _c_array(f"{P}rb", _flat(b, LR)),
                 _c_array(f"{P}rc", c), _c_array(f"{P}L", Ls, "int")]
        width = 2 * _OUTPUTS
        for k, (first, second, third) in enumerate(self.tables):
            L = Ls[k]
            every = first + second + third
            flat = [_flat(A, L) for A, _ in every] + [_flat(B, L) for _, B in every]
            inter = [flat[j][i] for i in range(len(flat[0])) for j in range(width)]
            parts.append(_c_array(f"{P}tab{k}", inter))
        K = len(self.sets)
        parts.append(f"static const double* const {P}tabs[{K}] = {{"
                     + ",".join(f"{P}tab{k}" for k in range(K)) + "};")
        parts.append(f"""
static AAPG_TLS double {P}last[4] = {{NAN, NAN, NAN, 0.0}};
static AAPG_TLS double {P}out[{_OUTPUTS * K}];

static void {P}eval(double x, double y, double z, int level)
{{
    if ({P}last[3] >= level && x == {P}last[0] && y == {P}last[1] && z == {P}last[2]) return;
    const int K = {K}, LR = {LR}, nt = level >= 3 ? {_OUTPUTS} : level == 2 ? 9 : 3;
    int Lmax = 0;
    for (int k = 0; k < K; ++k) {{
        int Lk = {P}L[k] - 3 + level;
        if (Lk > Lmax) Lmax = Lk;
    }}
    for (int j = 0; j < {_OUTPUTS} * K; ++j) {P}out[j] = 0.0;
    const double R = {self.radius!r};
    const double r2 = x * x + y * y + z * z, rho = R / r2;
    const double xr = x * rho, yr = y * rho, zr = z * rho, rr = R * rho;
    double Vd = R / sqrt(r2), Wd = 0.0;
    for (int m = 0; m <= Lmax; ++m) {{
        if (m > 0) {{
            const double cm = {P}rc[m];
            const double v = cm * (xr * Vd - yr * Wd), w = cm * (xr * Wd + yr * Vd);
            Vd = v; Wd = w;
        }}
        int ir = m * (LR + 1) - m * (m - 1) / 2;
        double V1 = 0.0, W1 = 0.0, V2 = 0.0, W2 = 0.0;
        for (int n = m; n <= Lmax; ++n, ++ir) {{
            double V, W;
            if (n == m) {{ V = Vd; W = Wd; }}
            else {{
                const double an = {P}ra[ir] * zr, bn = {P}rb[ir] * rr;
                V = an * V1 - bn * V2;
                W = an * W1 - bn * W2;
            }}
            V2 = V1; W2 = W1; V1 = V; W1 = W;
            for (int k = 0; k < K; ++k) {{
                const int Lt = {P}L[k], Lk = Lt - 3 + level;
                if (n > Lk) continue;
                const double* t = {P}tabs[k] + {2 * _OUTPUTS} * (m * (Lt + 1) - m * (m - 1) / 2 + n - m);
                double* o = {P}out + {_OUTPUTS} * k;
                for (int j = 0; j < nt; ++j) o[j] += t[j] * V + t[{_OUTPUTS} + j] * W;
            }}
        }}
    }}
    {P}last[0] = x; {P}last[1] = y; {P}last[2] = z; {P}last[3] = level;
}}

static double {P}get(double x, double y, double z, int level, int j)
{{
    {P}eval(x, y, z, level);
    return {P}out[j];
}}""")
        self._source = "\n".join(parts)
        return self._source

    def _py(self, k, j):
        first, second, third = self.tables[k]
        A, B = (first + second + third)[j]
        L = A.shape[0] - 1

        def fn(x, y, z):
            V, W = vw(x, y, z, self.radius, L)
            return harmonic_sum(A, B, V, W)
        return fn

    def _externs(self):
        """``{(set k, output j): Extern}``, j 0-2 the acceleration, 3-8 the Hessian
        (as :data:`HESSIAN`), 9-18 the third derivatives (as :data:`THIRD`). The
        partials of each are the externs of the next order. The evaluator's C is
        their shared C, emitted once however many of them a graph calls."""
        P = self.prefix
        nh = len(HESSIAN)
        index = {}                                       # sorted (i, j[, k]) -> output
        for j, idx in enumerate((*HESSIAN, *THIRD), start=3):
            index[idx] = j
        out = {}
        for k in range(len(self.sets)):
            # the highest order first: the partials name it
            for j in (*range(3 + nh, _OUTPUTS), *range(3, 3 + nh), *range(3)):
                level = _level(j)
                name = f"{P}{'ahd'[level - 1]}{k}_{j}"
                src = (f"double {name}(double x, double y, double z) "
                       f"{{ return {P}get(x, y, z, {level}, {_OUTPUTS * k + j}); }}")
                if level < 3:
                    idx = (j,) if j < 3 else HESSIAN[j - 3]
                    nxt = [out[k, index[tuple(sorted((*idx, i)))]] for i in range(3)]
                    partials = (lambda e: lambda g, args: [g.call(x, list(args)) for x in e])(nxt)
                else:
                    partials = _no_fourth_derivatives(name)
                out[k, j] = hvc.Extern(name, 3, self._py(k, j), partials, src, c_shared=self.c_source())
        return out


def _no_fourth_derivatives(name):
    def partials(graph, args):
        raise NotImplementedError(f"{name}: fourth derivatives of the potential are not provided")
    return partials


class GravityField:
    """A spherical-harmonics gravity field as a force model.

    ``field`` (a :class:`Field`) is truncated to ``degree`` and ``order``. With
    ``central`` (the default) the ``C_00`` term, the point mass with the field's own
    ``mu``, is included, so the field is the whole gravity of its body. The field is
    fixed in the body's frame: ``orientation`` gives its rotation from the
    propagation frame (default: the Earth's, GCRF to ITRF; ``None`` for a field fixed
    in the propagation frame). Time-dependent terms enter with their exact time
    functions; their spans' bounds become segment breakpoints.
    """

    def __init__(self, field, degree=None, order=None, central=True, orientation="earth"):
        if degree is not None:
            field = field.truncated(degree, order)
        C = field.C.copy()
        if not central:
            C[0, 0] = 0.0
        self.field = replace(field, C=C)
        if orientation == "earth":
            from analytical_astro_prop.frames import EarthOrientation
            orientation = EarthOrientation()
        self.orientation = orientation
        self.evaluator = _Evaluator([(self.field.C, self.field.S)] +
                                    [(t.C, t.S) for t in self.field.terms],
                                    self.field.mu, self.field.radius)

    def acceleration_body(self, r, epoch=None):
        """The body-fixed acceleration at the body-fixed ``r``, NumPy (checks)."""
        return acceleration(self.field, r, epoch)

    @functools.cached_property
    def _noncentral(self):
        """The same field without its point mass."""
        return GravityField(self.field, central=False, orientation=self.orientation)

    def on_graph(self, model):
        from analytical_astro_prop.frames import _dot
        if self.field.C[0, 0] != 0 and model.central(self.field.mu):
            return self._noncentral.on_graph(model)
        g = model.graph
        if self.orientation is not None:
            M = self.orientation.on_graph(model)
            rb = [_dot(g, M[i], model.r) for i in range(3)]
        else:
            M, rb = None, list(model.r)
        ext = self.evaluator.externs
        acc = [g.call(ext[0, j], rb) for j in range(3)]
        for k, term in enumerate(self.field.terms, start=1):
            f = self._time_function(model, term, f"_{self.evaluator.prefix}span{k}")
            for j in range(3):
                acc[j] = g.add(acc[j], g.mul(f, g.call(ext[k, j], rb)))
        if M is None:
            return acc
        return [_dot(g, [M[0][i], M[1][i], M[2][i]], acc) for i in range(3)]

    def _time_function(self, model, term, name):
        g = model.graph
        if model.epoch is None:
            raise ValueError("a time-dependent gravity field needs the propagator's epoch")
        since = g.add(model.t, g.const(model.epoch - term.reference))      # s since reference
        if term.kind == "const":
            f = g.one
        elif term.kind == "trend":
            f = g.mul(since, g.const(1.0 / JULIAN_YEAR))
        else:
            arg = g.mul(since, g.const(2 * math.pi / term.period))
            f = g.unary("cos" if term.kind == "cos" else "sin", arg)
        if term.start is None and term.end is None:
            return f
        for e in (term.start, term.end):
            if e is not None:
                model.add_breakpoint(e - model.epoch)
        (on,) = model.segment_data(name, 1, lambda a, b, t=term: [
            1.0 if _inside(t, model.epoch + (a + b) / 2) else 0.0])
        return g.mul(on, f)


def _inside(term, epoch):
    return (term.start is None or not epoch < term.start) and (term.end is None or epoch < term.end)
