"""Drag: geodetic coordinates, the density models on numbers and on the graph, and
the compiled force's exact Jacobian."""

import numpy as np
import pytest

from analytical_astro_prop import atmosphere
from analytical_astro_prop.nrlmsise00 import NRLMSISE00
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch

pytestmark = pytest.mark.data

EPOCH = Epoch.from_utc(2026, 12, 1, 21)
SC = atmosphere.IsotropicDrag(10.0, 2.2, 1000.0)
MODELS = {"exponential": atmosphere.SimpleExponential(3.0e-12, 400.0, 60.0),
          "harris_priester": atmosphere.HarrisPriester(), "nrlmsise00": NRLMSISE00()}


def test_geodetic_round_trip() -> None:
    """A point built from latitude, longitude and height converts back to them."""
    e = atmosphere.WGS84
    rng = np.random.default_rng(0)
    for _ in range(200):
        lat, lon, h = rng.uniform(-np.pi / 2, np.pi / 2), rng.uniform(-np.pi, np.pi), rng.uniform(-5, 40000)
        n_prime = e.a / np.sqrt(1 - e.e2 * np.sin(lat) ** 2)
        x = (n_prime + h) * np.cos(lat) * np.cos(lon)
        y = (n_prime + h) * np.cos(lat) * np.sin(lon)
        z = (n_prime * (1 - e.e2) + h) * np.sin(lat)
        got = e.geodetic(x, y, z)
        assert got[0] == pytest.approx(lat, abs=2e-15) and got[2] == pytest.approx(h, abs=1e-15 * (6378 + abs(h)))
        assert np.cos(got[1] - lon) == pytest.approx(1.0, abs=1e-15)


def test_harris_priester_table() -> None:
    """At the nodes the density is the table's: its minimum opposite the bulge,
    its maximum at the bulge."""
    hp = atmosphere.HarrisPriester()
    sun = [1.5e8, 0.0, 0.0]
    lag = hp.LAG
    for h, lo, hi in hp.table[1:-1]:
        r = h + atmosphere.WGS84.a
        bulge = [r * np.cos(lag), r * np.sin(lag), 0.0]
        assert hp.density(bulge, sun) == pytest.approx(hi, rel=1e-13)
        assert hp.density([-c for c in bulge], sun) == pytest.approx(lo, rel=1e-13)
    assert hp.density([atmosphere.WGS84.a + 1001.0, 0.0, 0.0], sun) == 0.0


@pytest.mark.parametrize("name", MODELS)
def test_compiled_drag_and_its_jacobian(name: str) -> None:
    """Compiled drag matches NumPy, and its exact Jacobian matches differences."""
    drag = atmosphere.Drag(MODELS[name], SC)
    prop = Propagator([drag], epoch=EPOCH, name=f"test_drag_{name}")
    rng = np.random.default_rng(1)
    for t in (0.0, 5000.0, 2.7 * 86400):
        for _ in range(4):
            u = rng.normal(size=3)
            r = u / np.linalg.norm(u) * rng.uniform(6600, 7200)
            v = np.cross([0, 0, 1.0], r)
            v = v / np.linalg.norm(v) * 7.6 + rng.normal(size=3) * 0.2
            a = drag.acceleration(r, v, EPOCH + t)
            # the air: an exact rate against a difference
            assert prop.acceleration(t, r, v) == pytest.approx(a, rel=2e-11, abs=2e-11 * np.abs(a).max())
            jac = prop.jacobian(t, r, v)[3:]
            fd = np.zeros((3, 6))
            for j in range(6):
                d = np.zeros(6)
                d[j] = 1e-3 if j < 3 else 1e-6
                hi = prop.acceleration(t, r + d[:3], v + d[3:])
                lo = prop.acceleration(t, r - d[:3], v - d[3:])
                fd[:, j] = (hi - lo) / (2 * d[j])
            for j in range(6):
                assert jac[:, j] == pytest.approx(fd[:, j], rel=1e-6, abs=1e-6 * np.abs(fd[:, j]).max())
