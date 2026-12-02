"""Orekit as a reference: its data, its JVM, and conversions to and from it.

The force models here are checked against Orekit's (tests/orekit). Orekit runs in a
JVM through ``orekit-jpype``; the ``orekit`` extra installs it with a JDK from a
wheel (``jdk4py``), so no system Java is needed::

    uv sync --extra orekit
    python -m analytical_astro_prop.orekit fetch      # orekit-data, pinned (about 40 MB)

``orekit-data`` (Earth orientation, leap seconds, JPL ephemerides, gravity fields,
space weather) is fetched at the commit :data:`DATA_COMMIT`, so that a comparison
is reproducible: Earth orientation and space weather files are updated monthly.
It goes to ``$OREKIT_DATA`` if set, else to the user cache.

Orekit works in SI units (m, m/s); this package in km and s. :func:`to_si` and
:func:`from_si` convert.
"""

import functools
import io
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

DATA_COMMIT = "fb5f0279320aacd8015780a7fda6f7f765a5ed4f"   # orekit-data, December 2026
_DATA_URL = ("https://gitlab.orekit.org/orekit/orekit-data/-/archive/{c}/"
             "orekit-data-{c}.zip")


def data_dir():
    """Where orekit-data is (or will be): ``$OREKIT_DATA``, else the user cache."""
    env = os.environ.get("OREKIT_DATA")
    if env:
        return Path(env)
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "analytical-astro-prop" / f"orekit-data-{DATA_COMMIT[:12]}"


def fetch_data(dest=None):
    """Download and unpack orekit-data at :data:`DATA_COMMIT` into ``dest`` (default
    :func:`data_dir`), unless it is there already. Returns the directory."""
    dest = Path(dest) if dest is not None else data_dir()
    if (dest / "tai-utc.dat").exists():
        return dest
    with urllib.request.urlopen(_DATA_URL.format(c=DATA_COMMIT), timeout=600) as r:
        blob = r.read()
    tmp = dest.with_name(dest.name + ".partial")
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        top = z.namelist()[0].split("/")[0]
        for info in z.infolist():
            name = info.filename.split("/", 1)[1] if "/" in info.filename else ""
            if not name or info.is_dir():
                continue
            out = tmp / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(info))
    if not (tmp / "tai-utc.dat").exists():
        raise RuntimeError(f"orekit-data archive {top} has no tai-utc.dat")
    tmp.rename(dest)
    return dest


def available():
    """Whether Orekit can be started: the package is installed and the data is there."""
    try:
        import orekit_jpype  # noqa: F401
    except ImportError:
        return False
    return (data_dir() / "tai-utc.dat").exists()


@functools.cache
def start():
    """Start the JVM and point Orekit at :func:`data_dir` (once per process)."""
    import orekit_jpype
    if not os.environ.get("JAVA_HOME"):
        try:
            import jdk4py   # the JDK from the orekit extra, used unless JAVA_HOME says otherwise
        except ImportError:
            pass
        else:
            os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
    orekit_jpype.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data
    setup_orekit_data(filenames=str(data_dir()), from_pip_library=False)
    return True


def to_si(km):
    """km (or km/s, km/s^2) to m."""
    return np.asarray(km, dtype=float) * 1e3


def from_si(m):
    """m (or m/s, m/s^2) to km."""
    return np.asarray(m, dtype=float) * 1e-3


def vector(xyz):
    """An Orekit ``Vector3D`` from three numbers."""
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    x, y, z = (float(c) for c in xyz)
    return Vector3D(x, y, z)


def array(v):
    """A NumPy array from an Orekit ``Vector3D``."""
    return np.array([v.getX(), v.getY(), v.getZ()])


def state(r, v, date, frame, mu):
    """An Orekit ``SpacecraftState`` at ``r`` (km), ``v`` (km/s) in ``frame`` at ``date``,
    on a Cartesian orbit about a body of ``mu`` (km^3/s^2)."""
    from org.orekit.orbits import CartesianOrbit
    from org.orekit.propagation import SpacecraftState
    from org.orekit.utils import PVCoordinates
    pv = PVCoordinates(vector(to_si(r)), vector(to_si(v)))
    return SpacecraftState(CartesianOrbit(pv, frame, date, float(mu) * 1e9))


def acceleration(force, s):
    """A force model's acceleration (km/s^2) at the ``SpacecraftState`` ``s``."""
    return from_si(array(force.acceleration(s, force.getParameters(s.getDate()))))


def zonal_field(body, degree):
    """An Orekit normalized gravity field provider with ``body``'s zonal harmonics to
    ``degree`` (``C_n0 = -J_n / sqrt(2n + 1)``), for a like-for-like comparison."""
    import math

    import jpype
    from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
    C = [[0.0] * (n + 1) for n in range(degree + 1)]
    S = [[0.0] * (n + 1) for n in range(degree + 1)]
    C[0][0] = 1.0
    for n, Jn in body.zonals(degree).items():
        C[n][0] = -Jn / math.sqrt(2 * n + 1)
    table = jpype.JArray(jpype.JDouble, 2)
    return GravityFieldFactory.getNormalizedProvider(body.radius * 1e3, body.mu * 1e9,
                                                     TideSystem.UNKNOWN, table(C), table(S))


class Reference:
    """Orekit's ``NumericalPropagator`` from an initial state, with ``forces`` (the
    central attraction is the orbit's ``mu``, added by Orekit), Dormand-Prince 8(5,3)
    at tight scalar tolerances, in Cartesian coordinates. With ``stm``, it integrates
    the state transition matrix too."""

    def __init__(self, s0, forces=(), *, rtol=1e-13, atol_m=1e-7, stm=False):
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.orbits import OrbitType
        from org.orekit.propagation.numerical import NumericalPropagator
        integrator = DormandPrince853Integrator(1e-6, 300.0, atol_m, rtol)
        self.propagator = NumericalPropagator(integrator)
        self.propagator.setOrbitType(OrbitType.CARTESIAN)
        for f in forces:
            self.propagator.addForceModel(f)
        self.propagator.setInitialState(s0)
        self.frame = s0.getFrame()
        self.harvester = self.propagator.setupMatricesComputation("stm", None, None) if stm else None

    def propagate(self, date):
        """``(r, v)`` in km, km/s at ``date`` (and with ``stm`` the 6 x 6 ``Phi``)."""
        s = self.propagator.propagate(date)
        pv = s.getPVCoordinates(self.frame)
        r, v = from_si(array(pv.getPosition())), from_si(array(pv.getVelocity()))
        if self.harvester is None:
            return r, v
        m = self.harvester.getStateTransitionMatrix(s)
        phi = np.array([[m.getEntry(i, j) for j in range(6)] for i in range(6)])
        return r, v, phi


def _main(argv):
    if argv[1:] == ["fetch"]:
        print(fetch_data())
        return 0
    print("usage: python -m analytical_astro_prop.orekit fetch", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(_main(sys.argv))
