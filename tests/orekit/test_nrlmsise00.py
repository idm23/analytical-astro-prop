"""NRLMSISE-00 and the CSSI space weather against Orekit: the model itself (its
``Output`` class, by reflection, as Orekit's own tests reach it), the space weather
inputs, the density at positions (apparent and mean local solar time), the drag,
and a day of drag through the storm of May 2024 with the state transition matrix.

The model agrees to round-off over all its branches, the space weather exactly.
At positions the density agrees to 2e-12, the round-off of its inputs (the frames,
the geodetic longitude and height). Over the day the orbits agree to 0.5 um and the
state transition matrices to 2e-10.

The comparison needs Orekit 13.1.9 or later: since 13.1.8 its apparent local solar
time is the Sun's hour angle in the Earth-fixed frame, and the mixing corrections
of He and O include 200 and 300 km.
"""

import math

import numpy as np
import pytest

from analytical_astro_prop import atmosphere as A
from analytical_astro_prop import gravity as G
from analytical_astro_prop import nrlmsise00 as msis
from analytical_astro_prop import orekit
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.spaceweather import cssi
from analytical_astro_prop.timescales import DAY, Epoch

pytestmark = pytest.mark.orekit

STORM = Epoch.from_utc(2024, 5, 10, 18)


@pytest.fixture(scope="module")
def ok(jvm):
    from org.orekit.bodies import CelestialBodyFactory, OneAxisEllipsoid
    from org.orekit.frames import FramesFactory
    from org.orekit.models.earth.atmosphere import NRLMSISE00
    from org.orekit.models.earth.atmosphere.data import CssiSpaceWeatherData
    from org.orekit.utils import Constants, IERSConventions
    itrf = FramesFactory.getITRF(IERSConventions.IERS_2010, True)
    earth = OneAxisEllipsoid(Constants.WGS84_EARTH_EQUATORIAL_RADIUS, Constants.WGS84_EARTH_FLATTENING, itrf)
    weather = CssiSpaceWeatherData(CssiSpaceWeatherData.DEFAULT_SUPPORTED_NAMES)
    atm = NRLMSISE00(weather, CelestialBodyFactory.getSun(), earth)
    return {"itrf": itrf, "gcrf": FramesFactory.getGCRF(), "weather": weather, "atm": atm,
            "mean": atm.withLocalSolarTimeMode(NRLMSISE00.LocalSolarTimeMode.MEAN)}


def _output(atm):
    """Orekit's ``NRLMSISE00.Output``: a constructor and ``gtd7d``, ``getDensity``."""
    import jpype
    from org.orekit.models.earth.atmosphere import NRLMSISE00
    D, I = jpype.java.lang.Double.TYPE, jpype.java.lang.Integer.TYPE
    cls = next(c for c in NRLMSISE00.class_.getDeclaredClasses() if c.getName().endswith("$Output"))
    cons = cls.getDeclaredConstructor(NRLMSISE00.class_, I, D, D, D, D, D, D, jpype.JArray(jpype.JDouble).class_)
    gtd7d = cls.getDeclaredMethod("gtd7d", D)
    get = cls.getDeclaredMethod("getDensity", I)
    for m in (cons, gtd7d, get):
        m.setAccessible(True)

    def density(doy, sec, lat, lon, lst, f107a, f107, ap, alt):
        out = cons.newInstance(atm, jpype.JInt(doy), sec, lat, lon, lst, f107a, f107, jpype.JArray(jpype.JDouble)(ap))
        gtd7d.invoke(out, jpype.JDouble(alt))
        return [float(get.invoke(out, jpype.JInt(k))) for k in range(9)]
    return density


@pytest.mark.parametrize("switch9", [1, -1])
def test_the_model(ok, switch9):
    """Random inputs, heights over every branch (and just either side of each)."""
    atm = ok["atm"] if switch9 == 1 else ok["atm"].withSwitch(9, -1)
    ref = _output(atm)
    sw = msis.switches({9: switch9})
    rng = np.random.default_rng(switch9 + 5)
    for _ in range(400):
        x = dict(doy=int(rng.integers(1, 367)), sec=rng.uniform(0, DAY), lat=rng.uniform(-90, 90),
                 lon=rng.uniform(-180, 180), lst=rng.uniform(0, 24), f107a=rng.uniform(65, 250),
                 f107=rng.uniform(65, 300), ap=list(rng.uniform(0, 300, 7)))
        alt = [rng.uniform(0, 1000), rng.uniform(70, 130),
               rng.choice(msis.BRANCH_HEIGHTS) + rng.normal() * 1e-3][rng.integers(3)]
        d = ref(alt=alt, **x)
        if not np.isfinite(d[5]):       # the model fails at some low heights in a storm: Orekit's too
            assert not np.isfinite(msis.density(alt=alt, sw=sw, **x))
            continue
        ours = msis.model(alt=alt, sw=sw, **x)
        # a species to 2e-14 of itself, or of the total mass (anomalous O's exponentials
        # leave its last digits to round-off where it is 1e-40 of the mass)
        floor = 2e-14 * d[5] / msis.AMU
        for k, name in enumerate(("He", "O", "N2", "O2", "Ar", "mass", "H", "N", "anomalous O")):
            if name != "mass":
                assert ours[name] == pytest.approx(d[k], rel=2e-14, abs=floor), name
        assert msis.density(alt=alt, sw=sw, **x) == pytest.approx(d[5], rel=2e-14)


def test_space_weather(ok):
    """The inputs at random instants, observed and predicted, are Orekit's exactly."""
    rng = np.random.default_rng(0)
    sw = cssi()
    for k in range(600):
        if k < 200:
            e = sw.last_observed + rng.uniform(-60, 60) * DAY
        else:
            e = Epoch.from_utc(int(rng.integers(1958, 2095)), int(rng.integers(1, 13)), 1) + rng.uniform(0, 28) * DAY
        d = orekit.date(e)
        w = ok["weather"]
        assert sw.inputs(e) == [w.getAverageFlux(d), w.getDailyFlux(d), *w.getAp(d)]


@pytest.mark.parametrize("lst", ["apparent", "mean"])
def test_density_and_drag(ok, lst):
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    ref = ok["atm"] if lst == "apparent" else ok["mean"]
    drag = A.Drag(msis.NRLMSISE00(lst=lst), A.IsotropicDrag(10.0, 2.2, 1000.0))
    ref_drag = DragForce(ref, IsotropicDrag(10.0, 2.2))
    rng = np.random.default_rng(3)
    for _ in range(60):
        e = cssi().last_observed + rng.uniform(-900, 30) * DAY
        d = orekit.date(e)
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(6450, 7400)
        v = np.cross([0, 0, 1.0], r)
        v = v / np.linalg.norm(v) * 7.6 + rng.normal(size=3) * 0.1
        rho = ref.getDensity(d, orekit.vector(r * 1e3), ok["gcrf"])
        assert drag.density(r, e) == pytest.approx(rho, rel=2e-11)
        a_ref = orekit.acceleration(ref_drag, orekit.state(r, v, d, ok["gcrf"], 398600.4415))
        v_air = orekit.array(ref.getVelocity(d, orekit.vector(r * 1e3), ok["gcrf"])) * 1e-3
        a = drag.acceleration(r, v, e, v_air=v_air)
        assert a == pytest.approx(a_ref, rel=2e-11, abs=2e-11 * np.abs(a_ref).max())


def test_a_day_through_the_storm(ok):
    """A day from 290 to 480 km in EIGEN-6S 8 x 8 with NRLMSISE-00 drag, from 18h on
    10 May 2024, with the state transition matrix: Ap rises from 105 to 271 at
    midnight. The orbit crosses the model's branch heights at 300, 320 and 450 km
    every revolution, where its density jumps; we restart at each, and at every
    3 hours, where the space weather changes, and at 0h UT1, where the day of the
    year does. Orekit integrates across them, so it is stopped at the same instants."""
    from org.orekit.forces.drag import DragForce, IsotropicDrag
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    field = G.eigen6s(8)
    d = orekit.date(STORM)
    r0 = np.array([6668.0, 0.0, 0.0])
    v0 = 7.786 * np.array([0.0, math.cos(0.9), math.sin(0.9)])
    prop = Propagator([G.GravityField(field), A.Drag(msis.NRLMSISE00(), A.IsotropicDrag(10.0, 2.2, 1000.0))],
                      epoch=STORM, name="test_leo_nrlmsise00")
    r, v, phi, kinks = prop.propagate(0.0, r0, v0, DAY, stm=True, events=True, rtol=1e-13, atol=1e-13)
    assert len(kinks) > 60
    stops = set(kinks)
    t = 0.0
    while t < DAY:
        t = prop.segment(t)[1]
        stops.add(min(t, DAY))
    ref_prop = orekit.Reference(orekit.state(r0, v0, d, ok["gcrf"], field.mu),
                                [HolmesFeatherstoneAttractionModel(ok["itrf"], GravityFieldFactory.getNormalizedProvider(8, 8)),
                                 DragForce(ok["atm"], IsotropicDrag(10.0, 2.2), False)], rtol=1e-14, atol_m=1e-9, stm=True)
    for t in sorted(stops)[:-1]:
        ref_prop.propagate(d.shiftedBy(float(t)))
    r_ref, v_ref, phi_ref = ref_prop.propagate(d.shiftedBy(DAY))
    assert np.linalg.norm(r - r_ref) < 5e-6           # 5 um (0.5 um seen)
    assert np.linalg.norm(v - v_ref) < 5e-9
    assert np.abs(phi - phi_ref).max() < 2e-9 * np.abs(phi_ref).max()
