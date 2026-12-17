"""A spherical-harmonics field: normalized coefficients and their time-dependent terms."""

import math
from dataclasses import dataclass, replace

import numpy as np

from analytical_astro_prop.timescales import DAY, Epoch
from analytical_astro_prop.types import FloatArray

JULIAN_YEAR = 365.25 * DAY



@dataclass(frozen=True)
class TimeTerm:
    """A time-dependent part of the coefficients: ``kind`` ``"const"`` (a piece valid
    over its span), ``"trend"`` (times the Julian years since ``reference``),
    ``"cos"`` or ``"sin"`` (of ``2 pi (t - reference) / period``, ``period`` in
    seconds). ``start`` and ``end`` (Epochs, or None) bound where it applies."""

    kind: str
    reference: Epoch
    C: FloatArray
    S: FloatArray
    period: float | None = None
    start: Epoch | None = None
    end: Epoch | None = None

    @property
    def degree(self) -> int:
        """Highest degree the term has coefficients for."""
        return self.C.shape[0] - 1

    def factor(self, epoch: Epoch) -> float:
        """The term's multiplier at an instant, zero outside its span.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        float
            The multiplier.
        """
        if (self.start is not None and epoch < self.start) or (self.end is not None and not epoch < self.end):
            return 0.0
        dt = epoch - self.reference
        if self.kind == "const":
            return 1.0
        if self.kind == "trend":
            return dt / JULIAN_YEAR
        w = 2 * math.pi / period_of(self)
        return math.cos(w * dt) if self.kind == "cos" else math.sin(w * dt)


@dataclass(frozen=True)
class Field:
    """Spherical harmonics: ``mu`` (km^3/s^2), ``radius`` (km), fully normalized ``C``
    and ``S`` ((N+1) x (N+1), lower triangular), ``terms`` (:class:`TimeTerm`),
    ``tide_system`` (``"tide_free"``, ``"zero_tide"`` or ``"unknown"``)."""

    mu: float
    radius: float
    C: FloatArray
    S: FloatArray
    terms: tuple[TimeTerm, ...] = ()
    tide_system: str = "unknown"
    name: str = ""

    @property
    def degree(self) -> int:
        """Highest degree the field has coefficients for."""
        return self.C.shape[0] - 1

    def truncated(self, degree: int, order: int | None = None) -> "Field":
        """The field with its higher degrees and orders dropped.

        Parameters
        ----------
        degree : int
            Highest degree to keep.
        order : int | None, default None
            Highest order to keep; by default the degree.

        Returns
        -------
        Field
            The truncated field, without the terms that became empty.
        """
        order = degree if order is None else order
        return replace(self, C=_truncate(self.C, degree, order), S=_truncate(self.S, degree, order),
                       terms=tuple(replace(t, C=_truncate(t.C, degree, order),
                                           S=_truncate(t.S, degree, order))
                                   for t in self.terms if not _empty(_truncate(t.C, degree, order),
                                                                     _truncate(t.S, degree, order))))

    def coefficients(self, epoch: Epoch | None = None) -> tuple[FloatArray, FloatArray]:
        """The coefficients at an instant.

        Parameters
        ----------
        epoch : Epoch | None, default None
            The instant; None for the static part alone.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            ``C`` and ``S``, as new arrays.
        """
        c_nm, s_nm = self.C.copy(), self.S.copy()
        if epoch is None:
            return c_nm, s_nm
        for t in self.terms:
            f = t.factor(epoch)
            if f:
                d = t.degree + 1
                c_nm[:d, :d] += f * t.C
                s_nm[:d, :d] += f * t.S
        return c_nm, s_nm

    def breakpoints(self) -> list[Epoch]:
        """The instants where a term starts or stops, at which the coefficients jump.

        Returns
        -------
        list[Epoch]
            The instants, in order.
        """
        out = set()
        for t in self.terms:
            for e in (t.start, t.end):
                if e is not None:
                    out.add(e)
        return sorted(out)


def _truncate(a_nm: FloatArray, degree: int, order: int) -> FloatArray:
    n = min(degree, a_nm.shape[0] - 1)
    out = np.zeros((n + 1, n + 1))
    for k in range(n + 1):
        mm = min(k, order)
        out[k, :mm + 1] = a_nm[k, :mm + 1]
    return out


def _empty(c_nm: FloatArray, s_nm: FloatArray) -> bool:
    return not (np.any(c_nm) or np.any(s_nm))


def norm_factor(n: int, m: int) -> float:
    """``N_nm`` with ``C_unnormalized = N_nm C_normalized``, by a product instead of factorials.

    Parameters
    ----------
    n : int
        Degree.
    m : int
        Order.

    Returns
    -------
    float
        The factor.
    """
    f = (2.0 if m else 1.0) * (2 * n + 1)
    for k in range(n - m + 1, n + m + 1):
        f /= k
    return math.sqrt(f)


def period_of(term: TimeTerm) -> float:
    """The period of a periodic term.

    Parameters
    ----------
    term : TimeTerm
        The term.

    Returns
    -------
    float
        The period, s.

    Raises
    ------
    ValueError
        If the term has none.
    """
    if term.period is None:
        raise ValueError(f"a {term.kind!r} gravity term needs a period")
    return term.period
