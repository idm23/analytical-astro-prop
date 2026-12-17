"""Space weather: the solar flux F10.7 and the geomagnetic index Ap, from CelesTrak's
CSSI file (``SpaceWeather-All-v1.2.txt`` in the data directory).

:class:`CssiSpaceWeather` reads it and gives the inputs of the NRLMSISE-00 atmosphere
as Orekit's ``CssiSpaceWeatherData`` does (13.1.9), so that the two models see the same
numbers:

- the daily flux: the observed F10.7 of the previous day;
- the average flux: the observed 81-day centred average of the day;
- Ap: the day's average, and the 3-hourly values now, 3, 6 and 9 hours ago, then the
  averages of the eight 3-hourly values before 12 and before 36 hours ago.

A file has observed days, then predicted days, then predicted months. Each value is
the one of the line at or before the date (a month's line holds for the month), the
3-hourly Ap only while observed (until a day after the last observed line; after
that the day's average). Orekit's loader takes the last daily prediction to be the
last line read before the monthly fit, which is the last monthly prediction, so it
never interpolates between months; nor does this. Values are constant over 3-hour
UTC intervals (:meth:`CssiSpaceWeather.cell`).
"""

import bisect
import functools
import math
from collections.abc import Callable
from pathlib import Path
from typing import TypeAlias

from analytical_astro_prop import data
from analytical_astro_prop.timescales import DAY, Epoch, _civil_from_days, _days_from_civil

HOUR = 3600.0

#: A day's row: the eight 3-hourly Ap values, the daily Ap, F10.7 and its 81-day average.
_Row: TypeAlias = tuple[list[float], float, float, float]


class CssiSpaceWeather:
    """The CSSI space weather file at ``path`` (default: the data directory's)."""

    def __init__(self, path: str | Path | None = None) -> None:
        path = Path(path) if path else data.path("CSSI-Space-Weather-Data", "SpaceWeather-All-v1.2.txt")
        self.path = path
        rows: dict[int, _Row] = {}
        last_observed = last_daily = None
        lines = path.read_text(encoding="utf-8").splitlines()
        for raw in lines:
            line = raw.strip()
            if line == "BEGIN DAILY_PREDICTED":
                last_observed = max(rows)
            elif line == "BEGIN MONTHLY_FIT":
                last_daily = max(rows)
            if len(line) != 130 or not _numeric(line[:4]):
                continue
            day = _days_from_civil(int(line[0:4]), int(line[5:7]), int(line[8:10]))
            if day in rows:                      # the first line of a date counts
                continue
            rows[day] = (
                [float(line[47 + 4 * i:50 + 4 * i]) for i in range(8)],    # 3-hourly Ap
                float(line[79:82]),                                          # daily Ap
                float(line[113:118]),                                        # F10.7 observed
                float(line[119:124]),                                        # its 81-day centred average
            )
        self.days = sorted(rows)                 # UTC MJD of each line
        self._rows = [rows[d] for d in self.days]
        self._dates = [Epoch.from_utc(*_civil_from_days(d)) for d in self.days]
        if last_observed is None or last_daily is None:
            raise ValueError(f"{path} has no DAILY_PREDICTED or MONTHLY_FIT section")
        self.last_observed = Epoch.from_utc(*_civil_from_days(last_observed))
        self.last_daily = Epoch.from_utc(*_civil_from_days(last_daily))

    @property
    def first(self) -> Epoch:
        """Start of the file's first day."""
        return self._dates[0]

    @property
    def last(self) -> Epoch:
        """Start of the file's last day."""
        return self._dates[-1]

    def _index(self, epoch: Epoch) -> int:
        """The line at or before ``epoch``, and the next (Orekit's neighbours)."""
        if epoch - self.first < 0 or epoch - self.last > 0:
            raise ValueError(f"no space weather at {epoch} (the file covers {self.first} to {self.last})")
        mjd = epoch.mjd_utc()
        i = bisect.bisect_right(self.days, math.floor(mjd)) - 1
        while i > 0 and epoch - self._dates[i] < 0:
            i -= 1
        while i + 1 < len(self.days) and not epoch - self._dates[i + 1] < 0:
            i += 1
        return min(i, len(self.days) - 2)

    def _linear(self, epoch: Epoch, field: Callable[[_Row], float]) -> float:
        i = self._index(epoch)
        a, b = self._dates[i], self._dates[i + 1]
        dt = b - a
        return field(self._rows[i]) * ((b - epoch) / dt) + field(self._rows[i + 1]) * ((epoch - a) / dt)

    def _daily(self, epoch: Epoch, field: Callable[[_Row], float]) -> float:
        if not epoch - self.last_daily > 0:
            return field(self._rows[self._index(epoch)])
        return self._linear(epoch, field)

    # -------------------------------------------------------------- Orekit's accessors

    def daily_flux(self, epoch: Epoch) -> float:
        """F10.7 (sfu) of the day before ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        float
            The flux.
        """
        return self._daily(epoch + -DAY, lambda r: r[2])

    def average_flux(self, epoch: Epoch) -> float:
        """The 81-day centred average of F10.7 (sfu) on the day of ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        float
            The flux.
        """
        return self._daily(epoch, lambda r: r[3])

    def daily_ap(self, epoch: Epoch) -> float:
        """The daily Ap on the day of ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        float
            The index.
        """
        return self._daily(epoch, lambda r: r[1])

    def three_hourly_ap(self, epoch: Epoch) -> float:
        """The 3-hourly Ap at ``epoch``, or the daily value where the file only predicts.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        float
            The index.
        """
        if epoch - (self.last_observed + DAY) < 0:
            i = self._index(epoch)
            k = min(int((epoch - self._dates[i]) / HOUR / 3), 7)
            return self._rows[i][0][k]
        return self.daily_ap(epoch)

    def average_ap(self, epoch: Epoch) -> float:
        """The average of the eight 3-hourly Ap values up to ``epoch``.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        float
            The index.
        """
        if not epoch - self.last_daily > 0:
            return sum(self.three_hourly_ap(epoch + -3 * HOUR * i) for i in range(8)) / 8
        return self.daily_ap(epoch)

    def ap(self, epoch: Epoch) -> list[float]:
        """NRLMSISE-00's seven Ap values: the day's, the 3-hourly now and 3, 6 and 9
        hours before, and the 24-hour averages up to 12 and to 36 hours before.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        list[float]
            The seven values.
        """
        return [self.daily_ap(epoch), self.three_hourly_ap(epoch),
                self.three_hourly_ap(epoch + -3 * HOUR), self.three_hourly_ap(epoch + -6 * HOUR),
                self.three_hourly_ap(epoch + -9 * HOUR), self.average_ap(epoch + -12 * HOUR),
                self.average_ap(epoch + -36 * HOUR)]

    def inputs(self, epoch: Epoch) -> list[float]:
        """``[F10.7 average, F10.7 of the day before, *ap]`` at ``epoch``: NRLMSISE-00's
        nine space weather inputs.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        list[float]
            The nine values.
        """
        return [self.average_flux(epoch), self.daily_flux(epoch), *self.ap(epoch)]

    # -------------------------------------------------------------- intervals

    @staticmethod
    def cell(epoch: Epoch) -> tuple[Epoch, Epoch]:
        """``(start, end)``: the 3-hour UTC interval (0h, 3h, ...) holding ``epoch``,
        over which the inputs are constant (or linear, past the daily predictions).

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        tuple[Epoch, Epoch]
            The interval's ends.
        """
        mjd = epoch.mjd_utc()
        day = math.floor(mjd)
        k = min(math.floor((mjd - day) * 8), 7)
        y, m, d = _civil_from_days(day)
        start = Epoch.from_utc(y, m, d, 3 * k)
        end = Epoch.from_utc(*_civil_from_days(day + 1)) if k == 7 else Epoch.from_utc(y, m, d, 3 * k + 3)
        return start, end


def _numeric(s: str) -> bool:
    try:
        float(s)
    except ValueError:
        return False
    return True


@functools.cache
def cssi() -> CssiSpaceWeather:
    """The data directory's CSSI file.

    Returns
    -------
    CssiSpaceWeather
        The file, read once per process.
    """
    return CssiSpaceWeather()

