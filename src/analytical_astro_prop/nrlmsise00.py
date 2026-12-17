"""The NRLMSISE-00 atmosphere (Picone, Hedin, Drob and Aikin, 2002), as Orekit has it.

:func:`model` is the model itself, ported from Orekit's ``NRLMSISE00`` (13.1.9), which
follows the NRL code: the densities of He, O, N2, O2, Ar, H, N and anomalous O and the
total mass density at a geodetic latitude, longitude and height, a day of the year,
a time of day, a local solar time, the solar flux F10.7 (the previous day's and its
81-day average) and the geomagnetic index Ap. It keeps the original's approximate
constants (``DEG_TO_RAD = 1.74533e-2`` ...) and its order of evaluation, so it
reproduces Orekit to round-off.

The model is written with ``hybrid_variational_compiler``'s functions, so the same
code runs on numbers (one branch taken, as in Orekit) and on graph nodes (both branches
recorded and the right one selected), whose derivatives are exact. Its branches
switch at fixed heights (:data:`BRANCH_HEIGHTS`), where the density jumps or kinks:
a propagator restarts there (:meth:`NRLMSISE00.kinks`).

:class:`NRLMSISE00` is the density model for :class:`~analytical_astro_prop.atmosphere.Drag`,
with the space weather from :mod:`~analytical_astro_prop.spaceweather`. It takes its
inputs as Orekit does: the day of the year and the time of day in UT1, the height and
latitude on the WGS84 ellipsoid, and the local solar time from the Sun's hour angle
(or, as an option, the mean local solar time).
"""

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, TypeAlias

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
from hybrid_variational_compiler import Node

from analytical_astro_prop.msis.constants import AMU, BRANCH_HEIGHTS, O_MASS, SPECIES
from analytical_astro_prop.msis.run import Densities, Run
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, Value

if TYPE_CHECKING:
    from analytical_astro_prop.atmosphere import Ellipsoid
    from analytical_astro_prop.eop import EOPTable
    from analytical_astro_prop.ephemerides import JPLEphemeris
    from analytical_astro_prop.propagation import Model
    from analytical_astro_prop.spaceweather import CssiSpaceWeather

#: The 24 switches and those of the cross terms (:func:`switches`).
Switches: TypeAlias = tuple[Sequence[float], Sequence[float]]

#: :data:`SPECIES` and :class:`Densities` are part of this module's interface.
__all__ = ["AMU", "BRANCH_HEIGHTS", "NRLMSISE00", "SPECIES", "Densities", "Switches", "density", "local_solar_time",
           "mean_solar_time", "model", "switches"]


def switches(changes: Mapping[int, int] | None = None) -> tuple[list[int], list[int]]:
    """The model's 24 switches and those of its cross terms, all on by default as in Orekit.

    Parameters
    ----------
    changes : Mapping[int, int] | None, default None
        Switches to set, as Orekit's ``withSwitch`` sets them: ``{9: -1}`` uses the Ap history instead of the daily Ap.

    Returns
    -------
    tuple[list[int], list[int]]
        The switches and the cross terms' switches.

    Raises
    ------
    ValueError
        If a switch number is not between 1 and 23.
    """
    sw, swc = [1] * 24, [1] * 24
    for k, v in (changes or {}).items():
        if not 1 <= k <= 23:
            raise ValueError(f"no switch {k}")
        if k == 9:
            sw[k] = v if v in (-1, 1) else 0
            swc[k] = 1 if abs(v) in (1, 2) else 0
        else:
            sw[k] = 1 if v == 1 else 0
            swc[k] = 1 if v > 0 else 0
    return sw, swc


def model(doy: Value, sec: Value, lat: Value, lon: Value, lst: Value, f107a: Value, f107: Value, ap: Sequence[Value],
          alt: Value, sw: Switches | None = None) -> Densities:
    """The atmosphere's composition at a place and time (the original's ``gtd7``), for numbers or graph nodes.

    Parameters
    ----------
    doy : Value
        Day of the year.
    sec : Value
        UT seconds of the day.
    lat : Value
        Geodetic latitude, degrees.
    lon : Value
        Longitude, degrees.
    lst : Value
        Local solar time, hours.
    f107a : Value
        81-day average of F10.7.
    f107 : Value
        F10.7 of the previous day.
    ap : Sequence[Value]
        Seven Ap values: the daily one, then the 3-hourly history (see
        :meth:`~analytical_astro_prop.spaceweather.CssiSpaceWeather.ap`).
    alt : Value
        Geodetic height, km.
    sw : Switches | None, default None
        The model's switches (:func:`switches`), by default all on.

    Returns
    -------
    Densities
        Number densities (m^-3) and the total mass density (kg/m^3) without anomalous oxygen.
    """
    return Run(doy, sec, lat, lon, lst, f107a, f107, ap, *(sw or switches())).gtd7(alt)


def density(doy: Value, sec: Value, lat: Value, lon: Value, lst: Value, f107a: Value, f107: Value, ap: Sequence[Value],
            alt: Value, sw: Switches | None = None) -> Value:
    """The total mass density with anomalous oxygen, the one that drag needs (the original's ``gtd7d``).

    Parameters
    ----------
    doy : Value
        Day of the year.
    sec : Value
        UT seconds of the day.
    lat : Value
        Geodetic latitude, degrees.
    lon : Value
        Longitude, degrees.
    lst : Value
        Local solar time, hours.
    f107a : Value
        81-day average of F10.7.
    f107 : Value
        F10.7 of the previous day.
    ap : Sequence[Value]
        Seven Ap values: the daily one, then the 3-hourly history (see
        :meth:`~analytical_astro_prop.spaceweather.CssiSpaceWeather.ap`).
    alt : Value
        Geodetic height, km.
    sw : Switches | None, default None
        The model's switches (:func:`switches`), by default all on.

    Returns
    -------
    Value
        Density, kg/m^3.
    """
    d = model(doy, sec, lat, lon, lst, f107a, f107, ap, alt, sw)
    return d.mass + AMU * O_MASS * d.anomalous_o


# ------------------------------------------------------------------ the density model


def local_solar_time(r: Sequence[Value], sun: Sequence[Value]) -> Value:
    """The apparent local solar time, from the Sun's hour angle (Orekit's ``APPARENT``).

    Parameters
    ----------
    r : Sequence[Value]
        Position, Earth-fixed.
    sun : Sequence[Value]
        The Sun's position, Earth-fixed.

    Returns
    -------
    Value
        Hours, from 0 at midnight.
    """
    y = sun[0] * r[1] - sun[1] * r[0]
    x = sun[0] * r[0] + sun[1] * r[1]
    return (math.pi + hvc.atan2(y, x)) * (12.0 / math.pi)


def mean_solar_time(sec: Value, lon: Value) -> Value:
    """The mean local solar time, UT plus longitude (Orekit's ``MEAN``).

    Parameters
    ----------
    sec : Value
        Seconds since 0h UT1.
    lon : Value
        Longitude, degrees.

    Returns
    -------
    Value
        Hours, in [0, 24).
    """
    lst = sec / 3600.0 + lon / 15.0
    if not isinstance(lst, Node):
        return lst - 24.0 * math.floor(lst / 24.0)
    return hvc.where(lst - 24.0, lst - 24.0, hvc.where(lst, lst, lst + 24.0))


class NRLMSISE00:
    """The NRLMSISE-00 density for :class:`~analytical_astro_prop.atmosphere.Drag`, with
    the space weather of ``space_weather`` (default the data directory's CSSI file),
    the Sun of ``ephemeris`` (default DE440), heights on ``ellipsoid``, the switches
    ``sw`` (:func:`switches`), UT1 from ``eop`` (default the data directory's) and the
    local solar time ``lst``: ``"apparent"`` (the Sun's hour angle, Orekit's default)
    or ``"mean"`` (UT plus longitude, the reference driver's).

    In a propagator the space weather, the day of the year and the UT1 time of day
    are segment data, exact: segments also end every 3 hours UTC, where the space
    weather changes, and at UT1 midnight, where the day of the year does. The
    propagation restarts where the height crosses one of :data:`BRANCH_HEIGHTS`."""

    def __init__(self, space_weather: "CssiSpaceWeather | None" = None, ephemeris: "JPLEphemeris | None" = None,
                 ellipsoid: "Ellipsoid | None" = None, sw: Switches | None = None, eop: "EOPTable | None" = None,
                 lst: Literal["apparent", "mean"] = "apparent") -> None:
        from analytical_astro_prop.atmosphere import WGS84
        if lst not in ("apparent", "mean"):
            raise ValueError(f"lst is 'apparent' or 'mean', not {lst!r}")
        self._space_weather = space_weather
        self._ephemeris = ephemeris
        self.ellipsoid = ellipsoid or WGS84
        self.sw = sw or switches()
        self._eop = eop
        self.lst = lst

    @property
    def space_weather(self) -> "CssiSpaceWeather":
        """The space weather, the data directory's CSSI file unless one was given."""
        if self._space_weather is None:
            from analytical_astro_prop.spaceweather import cssi
            self._space_weather = cssi()
        return self._space_weather

    @property
    def ephemeris(self) -> "JPLEphemeris":
        """The ephemeris the Sun comes from, DE440 unless one was given."""
        if self._ephemeris is None:
            from analytical_astro_prop.ephemerides import de440
            self._ephemeris = de440()
        return self._ephemeris

    @property
    def eop(self) -> "EOPTable":
        """The Earth orientation parameters that give UT1, the data directory's unless given."""
        if self._eop is None:
            from analytical_astro_prop import eop
            self._eop = eop.iers2010()
        return self._eop

    # -------------------------------------------------------------- time

    def _ut1(self, epoch: Epoch) -> Epoch:
        """UT1 as an Epoch's day and seconds."""
        from analytical_astro_prop.timescales import Epoch
        return Epoch.tai(epoch.day, epoch.sec + self.eop.at(epoch.mjd_utc()).ut1_tai)

    def time_of_day(self, epoch: Epoch) -> tuple[int, float]:
        """The day of the year and the time of day, in UT1.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        tuple[int, float]
            Day of the year, from 1, and seconds of the day.
        """
        from analytical_astro_prop.timescales import _civil_from_days, _days_from_civil
        u = self._ut1(epoch)
        y, _, _ = _civil_from_days(u.day)
        return u.day - _days_from_civil(y, 1, 1) + 1, u.sec

    def _ut1_midnight(self, day: int) -> Epoch:
        from analytical_astro_prop.timescales import Epoch
        e = Epoch.tai(day, 0.0)
        for _ in range(4):
            e = Epoch.tai(day, -self.eop.at(e.mjd_utc()).ut1_tai)
        return e

    def ut1_day(self, epoch: Epoch) -> tuple[Epoch, Epoch]:
        """The UT1 day holding an instant.

        Parameters
        ----------
        epoch : Epoch
            The instant.

        Returns
        -------
        tuple[Epoch, Epoch]
            The day's start and end.
        """
        day = self._ut1(epoch).day
        return self._ut1_midnight(day), self._ut1_midnight(day + 1)

    # -------------------------------------------------------------- density

    def density_at(self, r: npt.ArrayLike, epoch: Epoch, rotation: FloatArray) -> float:
        """The density at one position and instant, in NumPy.

        Parameters
        ----------
        r : npt.ArrayLike
            Position, km, GCRF.
        epoch : Epoch
            The instant.
        rotation : FloatArray
            The GCRF-to-ITRF rotation then.

        Returns
        -------
        float
            Density, kg/m^3.
        """
        rb = [float(c) for c in rotation @ np.asarray(r, float)]
        lat, lon, h = self.ellipsoid.geodetic(rb[0], rb[1], rb[2])
        doy, sec = self.time_of_day(epoch)
        if self.lst == "apparent":
            sun = [float(c) for c in rotation @ self.ephemeris.geocentric("sun", epoch)]
            lst = local_solar_time(rb, sun)
        else:
            lst = mean_solar_time(epoch - self.ut1_day(epoch)[0], math.degrees(lon))
        f107a, f107, *ap = self.space_weather.inputs(epoch)
        return float(density(doy, sec, math.degrees(lat), math.degrees(lon), lst, f107a, f107, ap, h, self.sw))

    def on_graph(self, model: "Model", r: Sequence[Node], rb: Sequence[Node]) -> Value:
        """Record the density on a model's graph, with its segment data, partitions and restarts.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.
        r : Sequence[Node]
            Position, km, GCRF.
        rb : Sequence[Node]
            The same position, Earth-fixed.

        Returns
        -------
        Value
            Density, kg/m^3.
        """
        from analytical_astro_prop.atmosphere import earth_fixed
        from analytical_astro_prop.spaceweather import CssiSpaceWeather
        g = model.graph
        epoch = model.require_epoch("NRLMSISE-00")
        lat, lon, h = self.ellipsoid.geodetic(rb[0], rb[1], rb[2])
        deg = 180.0 / math.pi

        def cell(t: float) -> tuple[float, float]:
            a, b = CssiSpaceWeather.cell(epoch + t)
            return a - epoch, b - epoch

        def ut1_day(t: float) -> tuple[float, float]:
            a, b = self.ut1_day(epoch + t)
            return a - epoch, b - epoch
        model.add_partition(cell)
        model.add_partition(ut1_day)
        doy, midnight = model.segment_data("_msis_day", 2, lambda a, b: [
            self.time_of_day(epoch + (a + b) / 2)[0], self.ut1_day(epoch + (a + b) / 2)[0] - epoch])
        # UT1 seconds of the day: UT1 - TAI is a cubic over a UTC day, so degree 3 is exact
        (sec,) = model.series("_msis_sec", lambda ts: np.array(
            [self.time_of_day(epoch + float(t))[1] for t in np.atleast_1d(ts)]), 3)
        weather = model.series("_msis_weather", lambda ts: np.array(
            [self.space_weather.inputs(epoch + float(t)) for t in np.atleast_1d(ts)]).T, 1)
        f107a, f107, *ap = (Node(g, i) for i in weather)
        if self.lst == "apparent":
            rotation, _ = earth_fixed(model)
            s = [Node(g, i) for i in self.ephemeris.on_graph(model, "sun")]
            sun = [rotation[i][0] * s[0] + rotation[i][1] * s[1] + rotation[i][2] * s[2] for i in range(2)]
            lst = local_solar_time(rb, sun)
        else:
            lst = mean_solar_time(Node(g, model.t) - Node(g, midnight), lon * deg)
        for height in BRANCH_HEIGHTS:
            model.add_event((h - height).id)
        return density(Node(g, doy), Node(g, sec), lat * deg, lon * deg, lst, f107a, f107, ap, h, self.sw)
