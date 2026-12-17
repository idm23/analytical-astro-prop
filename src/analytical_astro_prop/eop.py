"""Earth orientation parameters (EOP), from the IERS ``finals2000A.all`` file.

Daily values at 0h UTC of the pole's coordinates ``xp, yp``, ``UT1 - UTC``, the
length of day and the celestial pole offsets ``dX, dY`` (corrections to the IAU
2006/2000A precession-nutation's X and Y), with IERS Bulletin B values where the file
has them and Bulletin A (rapid service and predictions) elsewhere.

Between the days, the quantities are interpolated as Orekit does
(:class:`EOPTable`), so that between two midnights each is a single polynomial in
time. ``UT1 - UTC`` jumps by a second at a leap second; ``UT1 - TAI`` does not, so
that is what is interpolated.
"""

import functools
from dataclasses import dataclass, field

import numpy as np

from analytical_astro_prop import data
from analytical_astro_prop.timescales import tai_minus_utc
from analytical_astro_prop.types import FloatArray

ARCSEC = np.pi / (180 * 3600)
MAS = ARCSEC / 1000


def _field(line: str, start: int, width: int) -> float | None:
    s = line[start:start + width].strip()
    return float(s) if s else None


QUANTITIES = ("xp", "yp", "ut1_tai", "dx", "dy")


@dataclass(frozen=True)
class EOPValues:
    """The interpolated quantities at one date: ``xp, yp, dx, dy`` (rad) and ``ut1_tai`` (s)."""

    xp: float
    yp: float
    ut1_tai: float
    dx: float
    dy: float


@dataclass(frozen=True, eq=False)
class EOPPolynomials:
    """Over one day, each quantity as polynomial coefficients in ``tau = mjd - mjd[i]``
    (days), lowest power first."""

    xp: FloatArray
    yp: FloatArray
    ut1_tai: FloatArray
    dx: FloatArray
    dy: FloatArray

    def at(self, tau: float) -> EOPValues:
        """The quantities at ``tau`` days into the day.

        Parameters
        ----------
        tau : float
            Time since the day's start, days.

        Returns
        -------
        EOPValues
            The interpolated quantities.
        """
        def value(c: FloatArray) -> float:
            return float(np.polynomial.polynomial.polyval(tau, c))
        return EOPValues(xp=value(self.xp), yp=value(self.yp), ut1_tai=value(self.ut1_tai), dx=value(self.dx),
                         dy=value(self.dy))


@dataclass(frozen=True)
class EOPTable:
    """Daily EOP at 0h UTC: ``mjd`` (UTC days), ``xp, yp, dx, dy`` (rad), ``ut1_tai``
    (s) and ``lod`` (s).

    Interpolation follows Orekit's (``EOPHistory``, degree 3), so that the two
    agree to round-off: ``UT1 - TAI``, ``dX`` and ``dY`` by the cubic through the
    four nearest days; the pole by the cubic Hermite polynomial through the values
    and rates of the two days around, each day's rate being the derivative of the
    cubic through it, the day before and the two after.
    """

    mjd: FloatArray
    xp: FloatArray
    yp: FloatArray
    ut1_tai: FloatArray
    lod: FloatArray
    dx: FloatArray
    dy: FloatArray
    _xp_rates: FloatArray = field(init=False, repr=False, compare=False)
    _yp_rates: FloatArray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_xp_rates", self._node_rates(self.xp))
        object.__setattr__(self, "_yp_rates", self._node_rates(self.yp))

    def _neighbours(self, i: int) -> int:
        """The first of the four days used around day index ``i``."""
        return min(max(0, i - 1), len(self.mjd) - 4)

    def _node_rates(self, q: FloatArray) -> FloatArray:
        rates = np.empty(len(q))
        for i in range(len(q)):
            k = self._neighbours(i)
            x = self.mjd[k:k + 4] - self.mjd[i]
            c = np.linalg.solve(np.vander(x, 4, increasing=True), q[k:k + 4])
            rates[i] = c[1]
        return rates

    def day_index(self, mjd_utc: float) -> int:
        """The index of the day starting the interval holding ``mjd_utc``.

        Parameters
        ----------
        mjd_utc : float
            UTC modified Julian date.

        Returns
        -------
        int
            The index into the table.
        """
        i = int(np.searchsorted(self.mjd, mjd_utc, side="right")) - 1
        if i < 1 or i + 2 >= len(self.mjd):
            raise ValueError(f"no Earth orientation data around MJD {mjd_utc:.1f} "
                             f"(the table covers {self.mjd[0]:.0f} to {self.mjd[-1]:.0f})")
        return i

    def polynomials(self, i: int) -> EOPPolynomials:
        """On the day from ``mjd[i]`` to ``mjd[i + 1]``, each quantity as polynomial
        coefficients in ``tau = mjd - mjd[i]`` (days), lowest power first.

        Parameters
        ----------
        i : int
            The day's index.

        Returns
        -------
        EOPPolynomials
            The polynomials.
        """
        k = self._neighbours(i)
        x = self.mjd[k:k + 4] - self.mjd[i]
        vander = np.vander(x, 4, increasing=True)

        def cubic(q: FloatArray) -> FloatArray:
            return np.linalg.solve(vander, q[k:k + 4])
        # The pole: the cubic Hermite through the values and rates of the two days.
        x2 = self.mjd[i:i + 2] - self.mjd[i]
        hermite = np.array([[1.0, x, x * x, x ** 3] for x in x2] + [[0.0, 1.0, 2 * x, 3 * x * x] for x in x2])

        def pole(q: FloatArray, rates: FloatArray) -> FloatArray:
            return np.linalg.solve(hermite, np.concatenate([q[i:i + 2], rates[i:i + 2]]))
        return EOPPolynomials(xp=pole(self.xp, self._xp_rates), yp=pole(self.yp, self._yp_rates),
                              ut1_tai=cubic(self.ut1_tai), dx=cubic(self.dx), dy=cubic(self.dy))

    def at(self, mjd_utc: float) -> EOPValues:
        """The quantities interpolated at the UTC date ``mjd_utc``.

        Parameters
        ----------
        mjd_utc : float
            UTC modified Julian date.

        Returns
        -------
        EOPValues
            The interpolated quantities.
        """
        i = self.day_index(mjd_utc)
        return self.polynomials(i).at(mjd_utc - self.mjd[i])

    def ut1_utc(self, mjd_utc: float) -> float:
        """``UT1 - UTC`` (s) interpolated at a UTC date.

        Parameters
        ----------
        mjd_utc : float
            UTC modified Julian date.

        Returns
        -------
        float
            The difference, which jumps at leap seconds.
        """
        return self.at(mjd_utc).ut1_tai + tai_minus_utc(mjd_utc)


def parse_finals(text: str) -> EOPTable:
    """An :class:`EOPTable` from the text of a ``finals2000A`` file.

    Parameters
    ----------
    text : str
        The file's text.

    Returns
    -------
    EOPTable
        The table.
    """
    rows = []
    for line in text.splitlines():
        if len(line) < 79:
            continue
        mjd = _field(line, 7, 8)
        xa, ya, ua = _field(line, 18, 9), _field(line, 37, 9), _field(line, 58, 10)
        if mjd is None or xa is None or ya is None or ua is None:
            continue
        lod = _field(line, 79, 7) or 0.0
        dxa, dya = _field(line, 97, 9), _field(line, 116, 9)
        xb, yb, ub = _field(line, 134, 10), _field(line, 144, 10), _field(line, 154, 11)
        dxb, dyb = _field(line, 165, 10), _field(line, 175, 10)
        x = xb if xb is not None else xa
        y = yb if yb is not None else ya
        u = ub if ub is not None else ua
        dx = dxb if dxb is not None else (dxa or 0.0)
        dy = dyb if dyb is not None else (dya or 0.0)
        rows.append((mjd, x * ARCSEC, y * ARCSEC, u - tai_minus_utc(mjd), lod * 1e-3,
                     dx * MAS, dy * MAS))
    cols = [np.array(c) for c in zip(*rows, strict=True)]
    return EOPTable(*cols)


@functools.cache
def iers2010() -> EOPTable:
    """The EOP of the data directory (IAU 2000/2006, ``finals2000A.all``).

    Returns
    -------
    EOPTable
        The table, read once per process.
    """
    return parse_finals(data.path("Earth-Orientation-Parameters", "IAU-2000",
                                  "finals2000A.all").read_text())


