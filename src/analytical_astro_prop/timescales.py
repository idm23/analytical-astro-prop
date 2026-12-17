"""Time scales: TAI, UTC (with leap seconds), TT, TDB and UT1.

An :class:`Epoch` is an instant, kept as a TAI modified Julian day and the TAI seconds
into it, so that a date decades from J2000 keeps picosecond resolution. The other
scales are offsets from TAI:

    TT  = TAI + 32.184 s
    UTC = TAI - (TAI - UTC)          leap seconds since 1972, and the drifting offsets
                                     of 1961 to 1971, from the IERS / USNO table
    TDB = TT + 0.001658 sin g + 0.000014 sin 2g,  g = 357.53 + 0.9856003 d deg
                                     (d days from J2000; the approximation Orekit uses,
                                     good to about 30 us)
    UT1 = UTC + (UT1 - UTC)          from Earth orientation data
                                     (:mod:`~analytical_astro_prop.eop`)
"""

import functools
import math
import re
from dataclasses import dataclass
from typing import Self, overload

import numpy as np

from analytical_astro_prop import data
from analytical_astro_prop.types import FloatArray

DAY = 86400.0
JULIAN_CENTURY = 36525.0 * DAY
TT_MINUS_TAI = 32.184
MJD_J2000 = 51544.5          # J2000.0 = 2000-01-01T12:00:00 TT as a modified Julian date


@functools.cache
def leap_table() -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """``(mjd, offset, ref, rate)`` arrays from ``tai-utc.dat``: from UTC day ``mjd`` on,
    ``TAI - UTC = offset + (MJD_UTC - ref) * rate`` seconds.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        The four columns, one row per step of the table.
    """
    rows = []
    pat = re.compile(r"=JD\s+([\d.]+)\s+TAI-UTC=\s*([\d.]+)\s*S\s*\+\s*\(MJD\s*-\s*([\d.]+)\)\s*X\s*([\d.]+)")
    for line in data.path("tai-utc.dat").read_text().splitlines():
        m = pat.search(line)
        if m:
            jd, off, ref, rate = (float(x) for x in m.groups())
            rows.append((jd - 2400000.5, off, ref, rate))
    mjd, off, ref, rate = (np.array(c, dtype=np.float64) for c in zip(*rows, strict=True))
    return mjd, off, ref, rate


def tai_minus_utc(mjd_utc: float) -> float:
    """``TAI - UTC`` (s) on the UTC modified Julian date ``mjd_utc`` (0 before 1961).

    Parameters
    ----------
    mjd_utc : float
        UTC modified Julian date.

    Returns
    -------
    float
        The difference.
    """
    mjd, off, ref, rate = leap_table()
    k = np.searchsorted(mjd, mjd_utc, side="right") - 1
    if k < 0:
        return 0.0
    return float(off[k] + (mjd_utc - ref[k]) * rate[k])


def _days_from_civil(y: int, m: int, d: int) -> int:
    """The modified Julian day number of a proleptic Gregorian date."""
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    jdn = d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn - 2400001


def _civil_from_days(mjd: int) -> tuple[int, int, int]:
    """``(year, month, day)`` of a modified Julian day number."""
    a = mjd + 2400001 + 32044
    b = (4 * a + 3) // 146097
    c = a - 146097 * b // 4
    d = (4 * c + 3) // 1461
    e = c - 1461 * d // 4
    m = (5 * e + 2) // 153
    return 100 * b + d - 4800 + m // 10, m + 3 - 12 * (m // 10), e - (153 * m + 2) // 5 + 1


@dataclass(frozen=True, order=True)
class Epoch:
    """An instant: ``day`` (an integer TAI modified Julian day) and ``sec`` (TAI seconds
    into it, in [0, 86400))."""

    day: int
    sec: float

    @classmethod
    def tai(cls, day: int, sec: float = 0.0) -> Self:
        """From a TAI modified Julian day and seconds, normalized.

        Parameters
        ----------
        day : int
            TAI modified Julian day.
        sec : float, default 0.0
            Seconds of the day, which may lie outside it.

        Returns
        -------
        Self
            The instant.
        """
        whole = math.floor(sec / DAY)
        return cls(int(day) + whole, float(sec - whole * DAY))

    @classmethod
    def from_utc(cls, year: int, month: int, day: int, hour: int = 0, minute: int = 0,
                 second: float = 0.0) -> Self:
        """From a UTC calendar date (``second`` may reach 60 inside a leap second).

        Parameters
        ----------
        year : int
            Year.
        month : int
            Month, from 1.
        day : int
            Day of the month, from 1.
        hour : int, default 0
            Hour.
        minute : int, default 0
            Minute.
        second : float, default 0.0
            Second.

        Returns
        -------
        Self
            The instant.
        """
        mjd = _days_from_civil(year, month, day)
        sec = hour * 3600.0 + minute * 60.0 + second
        return cls.tai(mjd, sec + tai_minus_utc(mjd + min(sec, DAY - 1e-9) / DAY))

    @classmethod
    def from_tt(cls, mjd_tt: float) -> Self:
        """From a TT modified Julian date (a float; resolution about 1 us).

        Parameters
        ----------
        mjd_tt : float
            TT modified Julian date.

        Returns
        -------
        Self
            The instant.
        """
        day = math.floor(mjd_tt)
        return cls.tai(day, (mjd_tt - day) * DAY - TT_MINUS_TAI)

    @classmethod
    def j2000(cls) -> Self:
        """J2000.0, 2000-01-01T12:00:00 TT.

        Returns
        -------
        Self
            The instant.
        """
        return cls.tai(51544, DAY / 2 - TT_MINUS_TAI)

    def __add__(self, seconds: float) -> "Epoch":
        return Epoch.tai(self.day, self.sec + float(seconds))

    @overload
    def __sub__(self, other: "Epoch") -> float: ...
    @overload
    def __sub__(self, other: float) -> "Epoch": ...
    def __sub__(self, other: "Epoch | float") -> "float | Epoch":
        if isinstance(other, Epoch):
            return (self.day - other.day) * DAY + (self.sec - other.sec)
        return self + (-float(other))

    def tt_seconds(self) -> float:
        """TT seconds since J2000.0.

        Returns
        -------
        float
            The elapsed seconds.
        """
        return (self.day - 51544) * DAY + (self.sec + TT_MINUS_TAI - DAY / 2)

    def tt_centuries(self) -> float:
        """TT Julian centuries since J2000.0.

        Returns
        -------
        float
            The elapsed centuries.
        """
        return self.tt_seconds() / JULIAN_CENTURY

    def tdb_minus_tt(self) -> float:
        """``TDB - TT`` (s) at this instant, by its two leading annual terms.

        Returns
        -------
        float
            The difference, under 2 ms.
        """
        d = self.tt_seconds() / DAY
        g = math.radians(357.53 + 0.9856003 * d)
        return 0.001658 * math.sin(g) + 0.000014 * math.sin(2 * g)

    def tdb_seconds(self) -> float:
        """TDB seconds since J2000.0 (TDB).

        Returns
        -------
        float
            The elapsed seconds.
        """
        return self.tt_seconds() + self.tdb_minus_tt()

    def utc_offset(self) -> float:
        """``TAI - UTC`` (s) at this instant.

        Returns
        -------
        float
            The difference.
        """
        guess = self.day + self.sec / DAY
        off = tai_minus_utc(guess)
        for _ in range(3):
            off_new = tai_minus_utc(guess - off / DAY)
            if off_new == off:
                break
            off = off_new
        return off

    def mjd_utc(self) -> float:
        """The UTC modified Julian date (a float; within a leap second it repeats).

        Returns
        -------
        float
            The date.
        """
        return self.day + (self.sec - self.utc_offset()) / DAY

    def utc(self) -> tuple[int, int, int, int, int, float]:
        """``(year, month, day, hour, minute, second)`` in UTC.

        Returns
        -------
        tuple[int, int, int, int, int, float]
            The calendar date.
        """
        off = self.utc_offset()
        e = Epoch.tai(self.day, self.sec - off)
        y, m, d = _civil_from_days(e.day)
        h, rem = divmod(e.sec, 3600.0)
        mi, s = divmod(rem, 60.0)
        return y, m, d, int(h), int(mi), s

    def __repr__(self) -> str:
        y, m, d, h, mi, s = self.utc()
        return f"Epoch({y:04d}-{m:02d}-{d:02d}T{h:02d}:{mi:02d}:{s:09.6f} UTC)"
