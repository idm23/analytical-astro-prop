"""Relativity against Orekit: the Schwarzschild, Lense-Thirring and de Sitter terms'
accelerations, and their effect on propagations with the state transition matrix.

Orekit's de Sitter term mixes frames (see :mod:`analytical_astro_prop.relativity`):
it is compared with ``DeSitter(orekit_frame=True)``, and the difference from ours
is measured.
"""

import math

import numpy as np
import pytest

from analytical_astro_prop import orekit
from analytical_astro_prop import relativity as Rel
from analytical_astro_prop.forces import Gravity
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import DAY, Epoch

pytestmark = pytest.mark.orekit

MU = 398600.4415
EPOCH = Epoch.from_utc(2026, 11, 29, 21)


@pytest.fixture(scope="module")
def ok(jvm):
    from org.orekit.bodies import CelestialBodyFactory
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import IERSConventions
    return {"gcrf": FramesFactory.getGCRF(), "itrf": FramesFactory.getITRF(IERSConventions.IERS_2010, True),
            "sun": CelestialBodyFactory.getSun()}


def _orekit_terms(ok):
    from org.orekit.forces.gravity import DeSitterRelativity, LenseThirringRelativity, Relativity
    return [Relativity(MU * 1e9), LenseThirringRelativity(MU * 1e9, ok["itrf"]), DeSitterRelativity()]


def test_the_suns_frame(ok):
    """Orekit's Sun inertially oriented frame is :data:`SUN_FRAME`."""
    d = orekit.date(EPOCH)
    t = ok["gcrf"].getStaticTransformTo(ok["sun"].getInertiallyOrientedFrame(), d)
    M = np.array([orekit.array(t.transformVector(orekit.vector(c))) for c in np.eye(3)]).T
    assert np.abs(M - Rel.SUN_FRAME).max() < 1e-15


def test_accelerations(ok):
    s_ref, lt_ref, ds_ref = _orekit_terms(ok)
    s, lt = Rel.Schwarzschild(MU), Rel.LenseThirring(MU)
    ds, ds_orekit = Rel.DeSitter(), Rel.DeSitter(orekit_frame=True)
    rng = np.random.default_rng(0)
    off = []
    for _ in range(200):
        e = Epoch.tai(int(rng.uniform(48000, 61500)), rng.uniform(0, DAY))
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(6600, 45000)
        v = rng.normal(size=3) * 5
        state = orekit.state(r, v, orekit.date(e), ok["gcrf"], MU)
        a = orekit.acceleration(s_ref, state)
        assert s.acceleration(r, v) == pytest.approx(a, rel=1e-14, abs=1e-14 * np.abs(a).max())
        # the ITRF pole: within Orekit's 4e-12 rad
        a = orekit.acceleration(lt_ref, state)
        assert lt.acceleration(r, v, e) == pytest.approx(a, abs=1e-11 * np.linalg.norm(a))
        # the Sun's velocity per second of t, not of TDB: 3e-10
        a = orekit.acceleration(ds_ref, state)
        assert ds_orekit.acceleration(v, e) == pytest.approx(a, abs=1e-9 * np.linalg.norm(a))
        ours = ds.acceleration(v, e)
        off.append(math.degrees(math.acos(np.clip(ours @ a / np.linalg.norm(ours) / np.linalg.norm(a), -1, 1))))
    # the same size, about another axis
    assert 5 < np.median(off) < 40


def _effect(ok, ours, theirs, r0, v0, T, name, rtol=1e-14):
    """Each side's orbit with and without the terms: the terms' effects on the final
    position, ours and Orekit's, and the state transition matrices with them."""
    d = orekit.date(EPOCH)
    out = []
    for forces, ref_forces in (([], []), (ours, theirs)):
        prop = Propagator([Gravity(MU), *forces], epoch=EPOCH, name=f"{name}_{len(forces)}")
        r, v, phi = prop.propagate(0.0, r0, v0, T, stm=True, rtol=rtol, atol=1e-13)
        ref = orekit.Reference(orekit.state(r0, v0, d, ok["gcrf"], MU), ref_forces, rtol=1e-14, atol_m=1e-9, stm=True)
        out.append((r, ref.propagate(d.shiftedBy(T))))
    (r0_ours, (r0_ref, _, _)), (r_ours, (r_ref, _, phi_ref)) = out
    return r_ours - r0_ours, r_ref - r0_ref, r_ours - r_ref, phi, phi_ref


@pytest.mark.parametrize("orbit", ["leo", "geo"])
def test_propagations(ok, orbit):
    """A day of LEO (polar, 700 km) and five of GEO under all three terms: their
    effects (2.5 m and 0.6 m) agree to the integrations' noise, a few um."""
    if orbit == "leo":
        r0, v0, T = np.array([7078.0, 0.0, 0.0]), np.array([0.0, 0.05, 7.504]), DAY
    else:
        r0, v0, T = np.array([42164.0, 100.0, 0.0]), np.array([0.0, 3.0747, 0.05]), 5 * DAY
    ours = [Rel.Schwarzschild(MU), Rel.LenseThirring(MU), Rel.DeSitter(orekit_frame=True)]
    effect, effect_ref, dr, phi, phi_ref = _effect(ok, ours, _orekit_terms(ok), r0, v0, T, f"test_relativity_{orbit}")
    print(orbit, np.linalg.norm(effect), np.linalg.norm(effect - effect_ref), np.linalg.norm(dr),
          np.abs(phi - phi_ref).max() / np.abs(phi_ref).max())
    assert np.linalg.norm(effect) > 5e-4
    assert np.linalg.norm(effect - effect_ref) < 3e-8          # 30 um
    assert np.linalg.norm(dr) < 3e-8
    assert np.abs(phi - phi_ref).max() < 1e-10 * np.abs(phi_ref).max()
