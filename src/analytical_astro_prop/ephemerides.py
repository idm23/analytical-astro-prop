"""JPL planetary and lunar ephemerides, and third-body attraction.

:class:`JPLEphemeris` reads the JPL DE binary files (DE440 by default, from the data
directory): records of Chebyshev coefficients for the positions of the planets, the
Earth-Moon barycentre and the Sun about the solar system barycentre, and of the
Moon about the Earth, in km in the ICRF, over sub-intervals ("chunks") of a few days
in TDB. Positions relative to the Earth are in the GCRF.

In a propagator the positions are exact: each chunk's coefficients are segment
data (the propagation's segments also end where a chunk does), and the time
argument is TDB, ``t`` plus its periodic difference from TT, on the graph:

    TDB(t) - TDB(start) = (t - start) + d(t) - d(start),
    d = 0.001658 sin g + 0.000014 sin 2g,   g = 357.53 + 0.9856003 days since J2000 (deg)

(the model Orekit uses). So the bodies' positions and their time derivatives are
those of the ephemeris itself, with no refitting.
"""

import functools
import math
import struct

import numpy as np

from analytical_astro_prop import data
from analytical_astro_prop.propagation import chebyshev
from analytical_astro_prop.timescales import DAY, TT_MINUS_TAI, Epoch

BODIES = ("mercury", "venus", "emb", "mars", "jupiter", "saturn", "uranus", "neptune", "pluto", "moon", "sun")
_GM = {"sun": "GMS", "mercury": "GM1", "venus": "GM2", "emb": "GMB", "mars": "GM4", "jupiter": "GM5",
       "saturn": "GM6", "uranus": "GM7", "neptune": "GM8", "pluto": "GM9"}
_JD_MJD = 2400000.5
_G0, _G1 = math.radians(357.53), math.radians(0.9856003) / DAY       # rad, rad/s


def tdb_offset(epoch):
    """``TDB - TT`` (s) at ``epoch``, as on the graph."""
    g = _G0 + _G1 * epoch.tt_seconds()
    return math.sin(g) * (0.001658 + 2 * 0.000014 * math.cos(g))


def from_tdb(jd):
    """The instant whose TDB Julian date is ``jd``."""
    mjd = jd - _JD_MJD
    day = math.floor(mjd)
    sec = (mjd - day) * DAY - TT_MINUS_TAI
    d = 0.0
    for _ in range(8):
        d = tdb_offset(Epoch.tai(day, sec - d))
    return Epoch.tai(day, sec - d)


def tdb_between(e1, e0):
    """``TDB(e1) - TDB(e0)`` in seconds."""
    return (e1 - e0) + tdb_offset(e1) - tdb_offset(e0)


class JPLEphemeris:
    """A JPL DE binary ephemeris file (little- or big-endian)."""

    def __init__(self, path=None):
        path = path or data.path("DE-440-ephemerides", "lnxp1990.440")
        raw = open(path, "rb").read()
        self.path = path
        e = "<"
        if not 0 < struct.unpack_from("<i", raw, 2840)[0] < 10000:
            e = ">"
        self.title = raw[:252].decode("ascii", errors="replace")
        self.start_jd, self.end_jd, self.span = struct.unpack_from(e + "3d", raw, 2652)
        ncon = struct.unpack_from(e + "i", raw, 2676)[0]
        au, emrat = struct.unpack_from(e + "2d", raw, 2680)
        self.ipt = np.array(struct.unpack_from(e + "36i", raw, 2696)).reshape(12, 3)
        self.number = struct.unpack_from(e + "i", raw, 2840)[0]
        lpt = struct.unpack_from(e + "3i", raw, 2844)
        names = [raw[252 + 6 * i:258 + 6 * i] for i in range(min(ncon, 400))]
        names += [raw[2856 + 6 * i:2862 + 6 * i] for i in range(max(ncon - 400, 0))]
        ncoef = 2 + sum(int(n * s * (2 if i == 11 else 3)) for i, (_, n, s) in enumerate(self.ipt))
        ncoef += lpt[1] * lpt[2] * 3
        size = 8 * ncoef
        values = struct.unpack_from(e + f"{ncon}d", raw, size)
        self.constants = {n.decode().strip(): v for n, v in zip(names, values)}
        self.constants.setdefault("AU", au)
        self.constants.setdefault("EMRAT", emrat)
        self.au, self.emrat = self.constants["AU"], self.constants["EMRAT"]
        self.records = np.frombuffer(raw, dtype=e + "f8", offset=2 * size).reshape(-1, ncoef)
        self._origin = from_tdb(self.start_jd)

    def gm(self, body):
        """``mu`` (km^3/s^2) of ``body`` (also ``"earth"``), from the file's constants."""
        if body == "moon":
            return self.gm("emb") / (1 + self.emrat)
        if body == "earth":
            return self.emrat * self.gm("moon")
        return self.constants[_GM[body]] * self.au ** 3 / DAY ** 2

    # -------------------------------------------------------------- chunks

    def _layout(self, body):
        first, n, sub = self.ipt[BODIES.index(body)]
        return int(first), int(n), int(sub), self.span / sub * DAY

    @functools.lru_cache(maxsize=4096)
    def _chunk_at(self, body, k, i):
        """Chunk ``i`` of record ``k``: ``(start, end, D, coefficients (3, n))``."""
        first, n, sub, D = self._layout(body)
        rec_jd = self.start_jd + k * self.span
        start = from_tdb(rec_jd + i * D / DAY)
        end = from_tdb(rec_jd + (i + 1) * D / DAY)
        j = first - 1 + 3 * i * n
        C = np.array(self.records[k, j:j + 3 * n]).reshape(3, n)
        return start, end, D, C

    def chunk(self, body, epoch):
        """``(start, end, D, coefficients)`` of the chunk of ``body`` holding ``epoch``
        (``start <= epoch < end``, Epochs; ``D`` the nominal length, s)."""
        _, _, sub, D = self._layout(body)
        nrec = self.records.shape[0]
        x = tdb_between(epoch, self._origin) / DAY
        self._check(x, epoch)
        k = min(max(math.floor(x / self.span), 0), nrec - 1)
        i = min(max(math.floor((x - k * self.span) / (D / DAY)), 0), sub - 1)
        for _ in range(3):         # settle rounding at a boundary
            start, end, D, C = self._chunk_at(body, k, i)
            if epoch < start and (k, i) > (0, 0):
                k, i = (k, i - 1) if i else (k - 1, sub - 1)
            elif not epoch < end and (k, i) < (nrec - 1, sub - 1):
                k, i = (k, i + 1) if i < sub - 1 else (k + 1, 0)
            else:
                break
        return self._chunk_at(body, k, i)

    def _check(self, days, epoch):
        if not -1e-6 <= days <= self.records.shape[0] * self.span + 1e-6:
            raise ValueError(f"{epoch} is outside the ephemeris (JD {self.start_jd} to {self.end_jd} TDB)")

    # -------------------------------------------------------------- positions

    def raw(self, body, epoch):
        """The file's position of ``body`` (km, ICRF): barycentric, the Moon geocentric."""
        start, _, D, C = self.chunk(body, epoch)
        u = 2 * tdb_between(epoch, start) / D - 1
        return np.polynomial.chebyshev.chebval(u, C.T)

    def raw_rate(self, body, epoch):
        """The time derivative of :meth:`raw` (km/s), per second of ``t`` (TT): the
        polynomials' derivative in TDB, times ``dTDB/dTT``, as on the graph."""
        start, _, D, C = self.chunk(body, epoch)
        u = 2 * tdb_between(epoch, start) / D - 1
        g = _G0 + _G1 * epoch.tt_seconds()
        rate = 1 + _G1 * (math.cos(g) * 0.001658 + 2 * 0.000014 * math.cos(2 * g))
        return np.polynomial.chebyshev.chebval(u, np.polynomial.chebyshev.chebder(C.T)) * (2 / D * rate)

    def earth(self, epoch):
        """The Earth's barycentric position (km)."""
        return self.raw("emb", epoch) - self.raw("moon", epoch) / (1 + self.emrat)

    def geocentric(self, body, epoch):
        """``body``'s position relative to the Earth (km, GCRF)."""
        if body == "moon":
            return self.raw("moon", epoch)
        if body == "emb":
            return self.raw("moon", epoch) / (1 + self.emrat)
        return self.raw(body, epoch) - self.earth(epoch)

    def geocentric_velocity(self, body, epoch):
        """``body``'s velocity relative to the Earth (km/s, GCRF)."""
        moon = self.raw_rate("moon", epoch)
        if body == "moon":
            return moon
        if body == "emb":
            return moon / (1 + self.emrat)
        return self.raw_rate(body, epoch) - (self.raw_rate("emb", epoch) - moon / (1 + self.emrat))

    # -------------------------------------------------------------- on a graph

    def on_graph(self, model, body):
        """``body``'s geocentric position (three steps) on ``model``'s graph, exact."""
        key = ("_jpl", id(self), body)
        if key in model.shared:
            return model.shared[key]
        g = model.graph
        if body == "moon":
            out = self._raw_steps(model, "moon")
        elif body == "emb":
            k = g.const(1 / (1 + self.emrat))
            out = [g.mul(k, c) for c in self._raw_steps(model, "moon")]
        else:
            earth = self._earth_steps(model)
            out = [g.sub(b, e) for b, e in zip(self._raw_steps(model, body), earth)]
        model.shared[key] = out
        return out

    def _earth_steps(self, model):
        key = ("_jpl", id(self), "earth")
        if key not in model.shared:
            g = model.graph
            k = g.const(1 / (1 + self.emrat))
            model.shared[key] = [g.sub(b, g.mul(k, m)) for b, m in
                                 zip(self._raw_steps(model, "emb"), self._raw_steps(model, "moon"))]
        return model.shared[key]

    def _tdb_steps(self, model):
        """``TDB - TT`` at ``t`` (a step), from ``g`` at the segment's start."""
        key = ("_tdb",)
        if key not in model.shared:
            g = model.graph
            epoch = model.epoch
            ga, ta = model.segment_data("_tdbg", 2, lambda a, b: [_G0 + _G1 * (epoch + a).tt_seconds(), a])
            ang = g.add(ga, g.mul(g.const(_G1), g.sub(model.t, ta)))
            s, c = g.unary("sin", ang), g.unary("cos", ang)
            model.shared[key] = g.mul(s, g.add(g.const(0.001658), g.mul(g.const(2 * 0.000014), c)))
        return model.shared[key]

    def _raw_steps(self, model, body):
        key = ("_jpl_raw", id(self), body)
        if key in model.shared:
            return model.shared[key]
        g = model.graph
        epoch = model.epoch
        _, n, _, D = self._layout(body)

        def provide(a, b):
            start, _, _, C = self.chunk(body, epoch + (a + b) / 2)
            return [*C.ravel(), (start - epoch) + tdb_offset(start)]

        p = model.segment_data(f"_jpl{self.number}_{body}", 3 * n + 1, provide)
        model.add_partition(lambda t: self._cell(body, epoch, t))
        x = g.add(g.sub(model.t, p[-1]), self._tdb_steps(model))      # TDB(t) - TDB(start)
        u = g.sub(g.mul(x, g.const(2.0 / D)), g.one)
        out = [chebyshev(g, p[c * n:(c + 1) * n], u) for c in range(3)]
        model.shared[key] = out
        return out

    def _cell(self, body, epoch, t):
        start, end, _, _ = self.chunk(body, epoch + t)
        return start - epoch, end - epoch


@functools.cache
def de440():
    """DE440 from the data directory."""
    return JPLEphemeris()


class ThirdBody:
    """The attraction of ``body`` (``"sun"``, ``"moon"``, a planet) on an Earth
    orbiter, relative to the Earth:

        a = mu (d / |d|^3 - s / |s|^3),   s the body's geocentric position, d = s - r

    with ``mu`` and the positions from ``ephemeris`` (default DE440)."""

    def __init__(self, body, ephemeris=None, mu=None):
        self.body = body
        self.ephemeris = ephemeris or de440()
        self.mu = self.ephemeris.gm(body) if mu is None else mu

    def acceleration(self, r, epoch):
        """NumPy, for checks."""
        s = self.ephemeris.geocentric(self.body, epoch)
        d = s - np.asarray(r, float)
        return self.mu * (d / np.linalg.norm(d) ** 3 - s / np.linalg.norm(s) ** 3)

    def on_graph(self, model):
        g = model.graph
        s = self.ephemeris.on_graph(model, self.body)
        d = [g.sub(si, ri) for si, ri in zip(s, model.r)]

        def inv3(v):
            n2 = g.add(g.add(g.mul(v[0], v[0]), g.mul(v[1], v[1])), g.mul(v[2], v[2]))
            return g.div(g.const(self.mu), g.mul(n2, g.sqrt(n2)))
        kd, ks = inv3(d), inv3(s)
        return [g.sub(g.mul(kd, di), g.mul(ks, si)) for di, si in zip(d, s)]
