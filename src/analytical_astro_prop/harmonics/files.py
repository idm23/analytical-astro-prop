"""Gravity field files: the ICGEM, SHM, GRGS, EGM and SHA formats, read as Orekit's readers do."""

import re
from pathlib import Path
from typing import Literal, TypeAlias

import numpy as np

from analytical_astro_prop import data
from analytical_astro_prop.harmonics.compression import open_bytes
from analytical_astro_prop.harmonics.field import JULIAN_YEAR, Field, TimeTerm, norm_factor
from analytical_astro_prop.timescales import TT_MINUS_TAI, Epoch, _days_from_civil
from analytical_astro_prop.types import FloatArray

#: The gravity field file formats :func:`read` knows.
GravityFormat: TypeAlias = Literal["icgem", "shm", "grgs", "egm", "sha"]


def _num(s: str) -> float:
    return float(s.replace("D", "E").replace("d", "e"))


def _date(field: str) -> Epoch:
    """An ICGEM date ``yyyymmdd[.hhmm]``: 12:00 TT without a time, as Orekit reads it."""
    y, mo, d = int(field[0:4]), int(field[4:6]), int(field[6:8])
    sec = 43200.0
    if len(field) > 8:
        sec = int(field[9:11]) * 3600 + int(field[11:13]) * 60
    return tt_epoch(y, mo, d, sec)


def tt_epoch(y: int, mo: int, d: int, sec: float = 43200.0) -> Epoch:
    """The instant of a TT calendar date.

    Parameters
    ----------
    y : int
        Year.
    mo : int
        Month, from 1.
    d : int
        Day of the month, from 1.
    sec : float, default 43200.0
        Seconds of the day, by default noon.

    Returns
    -------
    Epoch
        The instant.
    """
    return Epoch.tai(_days_from_civil(y, mo, d), sec - TT_MINUS_TAI)


class _Coeffs:
    def __init__(self) -> None:
        self.C, self.S = {}, {}

    def set(self, n: int, m: int, c: float, s: float) -> None:
        self.C[n, m], self.S[n, m] = c, s

    def arrays(self, degree: int | None = None) -> tuple[FloatArray, FloatArray]:
        nmax = max((n for n, _ in self.C), default=0) if degree is None else degree
        c_nm, s_nm = np.zeros((nmax + 1, nmax + 1)), np.zeros((nmax + 1, nmax + 1))
        for (n, m), v in self.C.items():
            if n <= nmax:
                c_nm[n, m] = v
                s_nm[n, m] = self.S[n, m]
        return c_nm, s_nm


def _normalize(c_nm: FloatArray, s_nm: FloatArray) -> tuple[FloatArray, FloatArray]:
    for n in range(c_nm.shape[0]):
        for m in range(n + 1):
            f = norm_factor(n, m)
            c_nm[n, m] /= f
            s_nm[n, m] /= f
    return c_nm, s_nm


_ICGEM_ERRORS = {"no": 0, "calibrated": 2, "formal": 2, "calibrated_and_formal": 4}
_PERIODIC = {"acos": "cos", "asin": "sin"}


def _icgem(text: str, name: str) -> Field:
    head, mu, ae, tide, normalized, version, degree, nerr = True, None, None, "unknown", True, 1.0, None, 0
    static = _Coeffs()
    ref = None                 # format 1.0: the one reference date (gfct lines)
    groups: dict[tuple[str, float | None, Epoch | None, Epoch | None], _Coeffs] = {}   # (kind, period, t0, t1)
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
    c_nm, s_nm = static.arrays(degree)
    if not normalized:
        c_nm, s_nm = _normalize(c_nm, s_nm)
    terms = []
    for (kind, period, t0, t1), co in groups.items():
        t_c, t_s = co.arrays()
        if not normalized:
            t_c, t_s = _normalize(t_c, t_s)
        reference = ref if t0 is None else t0
        if reference is None:
            raise ValueError(f"{name}: time-dependent coefficients without a reference date")
        terms.append(TimeTerm(kind, reference, t_c, t_s, period, t0, t1))
    if c_nm[0, 0] == 0.0:
        c_nm[0, 0] = 1.0
    mu, ae = _header(mu, ae, name)
    return Field(mu * 1e-9, ae * 1e-3, c_nm, s_nm, tuple(terms), tide, name)


def _shm(text: str, name: str) -> Field:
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
                ref = tt_epoch(int(tab[7][0:4]), int(tab[7][4:6]), int(tab[7][6:8]))
            else:
                static.set(n, m, _num(tab[3]), _num(tab[4]))
    return _with_dot(mu, ae, static, dot, ref, degree, normalized, tide, name)


def _with_dot(mu: float | None, ae: float | None, static: _Coeffs, dot: _Coeffs, ref: Epoch | None,
              degree: int | None, normalized: bool, tide: str, name: str) -> Field:
    c_nm, s_nm = static.arrays(degree)
    if not normalized:
        c_nm, s_nm = _normalize(c_nm, s_nm)
    if c_nm[0, 0] == 0.0:
        c_nm[0, 0] = 1.0
    terms: tuple[TimeTerm, ...] = ()
    if dot.C:
        if ref is None:
            raise ValueError(f"{name}: coefficient rates without a reference date")
        d_c, d_s = dot.arrays()
        if not normalized:
            d_c, d_s = _normalize(d_c, d_s)
        terms = (TimeTerm("trend", ref, d_c, d_s),)
    mu, ae = _header(mu, ae, name)
    return Field(mu * 1e-9, ae * 1e-3, c_nm, s_nm, terms, tide, name)


_REAL = r"[-+]?\d?\.\d+[eEdD][-+]\d\d"


def _header(mu: float | None, ae: float | None, name: str) -> tuple[float, float]:
    """The gravity constant and reference radius a file's header gave."""
    if mu is None or ae is None:
        raise ValueError(f"{name}: the header gives no gravity constant or reference radius")
    return mu, ae


def _match(pattern: str, line: str, name: str) -> re.Match[str]:
    m = re.match(pattern, line)
    if m is None:
        raise ValueError(f"{name}: unexpected line {line!r}")
    return m


def _grgs(text: str, name: str) -> Field:
    lines = text.splitlines()
    m3 = _match(rf"^\s*({_REAL})\s*({_REAL})\s*({_REAL})\s*({_REAL})\s*$", lines[2], name)
    ae, mu = _num(m3.group(1)), _num(m3.group(3))
    year = int(_match(r"^\s*REFERENCE\s+DATE\s+:\s+(\d+)\.0+\s*$", lines[3], name).group(1))
    degree = int(_match(r"^\s*MAXIMAL\s+DEGREE\s+:\s+(\d+)\s.*$", lines[4], name).group(1))
    static, dot = _Coeffs(), _Coeffs()
    pat = re.compile(rf"^([ 0-9]{{3}})([ 0-9]{{3}})( {{3}}|DOT)\s*({_REAL})\s*({_REAL})"
                     rf"\s*({_REAL})\s*({_REAL})(\s+[0-9]+)?\s*$")
    for line in lines[6:]:
        mm = pat.match(line)
        if not mm:
            raise ValueError(f"{name}: unexpected GRGS line {line!r}")
        n, m = int(mm.group(1)), int(mm.group(2))
        target = dot if mm.group(3).strip() == "DOT" else static
        target.set(n, m, _num(mm.group(4)), _num(mm.group(5)))
    return _with_dot(mu, ae, static, dot, tt_epoch(year, 1, 1), degree, True, "unknown", name)


def _egm(text: str, name: str, wgs84: bool = False) -> Field:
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
    c_nm, s_nm = co.arrays()
    if c_nm[0, 0] == 0.0:
        c_nm[0, 0] = 1.0
    return Field(mu * 1e-9, ae * 1e-3, c_nm, s_nm, (), tide, name)


def _sha(text: str, name: str) -> Field:
    lines = text.splitlines()
    h = lines[0].split()
    mu, ae, degree = _num(h[0]), _num(h[1]), int(h[2])
    co = _Coeffs()
    co.set(0, 0, 1.0, 0.0)
    for line in lines[1:]:
        tab = line.split()
        if tab:
            co.set(int(tab[0]), int(tab[1]), _num(tab[2]), _num(tab[3]))
    c_nm, s_nm = co.arrays(degree)
    return Field(mu * 1e-9, ae * 1e-3, c_nm, s_nm, (), "unknown", name)


def read(source: str | Path | bytes, name: str | None = None, fmt: GravityFormat | None = None) -> Field:
    """A field from a gravity field file, compressed or not.

    Parameters
    ----------
    source : str | Path | bytes
        A path, or the file's bytes.
    name : str | None, default None
        The field's name; by default the file's.
    fmt : GravityFormat | None, default None
        The file's format; by default guessed from its content.

    Returns
    -------
    Field
        The field.

    Raises
    ------
    ValueError
        If bytes come without a name, or the file does not follow its format.
    """
    if not name:
        if isinstance(source, bytes):
            raise ValueError("a gravity field read from bytes needs a name")
        name = Path(source).name
    text = open_bytes(source).decode("utf-8", errors="replace")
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


def eigen6s(degree: int | None = None, order: int | None = None) -> Field:
    """EIGEN-6S (degree 240, time variable to 50) from the data directory.

    Parameters
    ----------
    degree : int | None, default None
        Highest degree to keep; by default all.
    order : int | None, default None
        Highest order to keep; by default the degree.

    Returns
    -------
    Field
        The field.
    """
    f = read(data.path("Potential", "eigen-6s.gfc"))
    return f if degree is None else f.truncated(degree, order)
