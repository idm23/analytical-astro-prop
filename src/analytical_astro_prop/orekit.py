"""Orekit as a reference: its data, its JVM, and conversions to and from it.

The force models here are checked against Orekit's (tests/orekit). Orekit runs in a
JVM through ``orekit-jpype``; the ``orekit`` extra installs it with a JDK from a
wheel (``jdk4py``), so no system Java is needed::

    uv sync --extra orekit
    python -m analytical_astro_prop.data fetch        # orekit-data, pinned (about 40 MB)

Orekit reads the same data directory as this package
(:mod:`~analytical_astro_prop.data`), so the two use the same leap seconds, Earth
orientation, ephemerides and gravity fields.

Orekit works in SI units (m, m/s); this package in km and s. :func:`to_si` and
:func:`from_si` convert.
"""

import functools
import importlib.util
import math
import os
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from analytical_astro_prop import data
from analytical_astro_prop.constants import Body
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray

if TYPE_CHECKING:
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    from org.orekit.forces import ForceModel
    from org.orekit.forces.gravity.potential import NormalizedSphericalHarmonicsProvider
    from org.orekit.frames import Frame
    from org.orekit.propagation import SpacecraftState
    from org.orekit.time import AbsoluteDate


def available() -> bool:
    """Whether Orekit can be started: the package is installed and the data is there.

    Returns
    -------
    bool
        True if both are there.
    """
    if importlib.util.find_spec("orekit_jpype") is None:
        return False
    return data.available()


@functools.cache
def start() -> bool:
    """Start the JVM and point Orekit at :func:`data_dir` (once per process).

    Returns
    -------
    bool
        True once the JVM is running.
    """
    import orekit_jpype
    if not os.environ.get("JAVA_HOME"):
        try:
            import jdk4py  # the JDK from the orekit extra, used unless JAVA_HOME says otherwise
        except ImportError:
            pass
        else:
            os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
    orekit_jpype.initVM()
    from orekit_jpype.pyhelpers import setup_orekit_data
    setup_orekit_data(filenames=str(data.data_dir()), from_pip_library=False)
    return True


def to_si(km: npt.ArrayLike) -> FloatArray:
    """km (or km/s, km/s^2) to m.

    Parameters
    ----------
    km : npt.ArrayLike
        Values in kilometres.

    Returns
    -------
    FloatArray
        The values in metres.
    """
    return np.asarray(km, dtype=float) * 1e3


def from_si(m: npt.ArrayLike) -> FloatArray:
    """m (or m/s, m/s^2) to km.

    Parameters
    ----------
    m : npt.ArrayLike
        Values in metres.

    Returns
    -------
    FloatArray
        The values in kilometres.
    """
    return np.asarray(m, dtype=float) * 1e-3


def vector(xyz: Iterable[float]) -> "Vector3D":
    """An Orekit ``Vector3D`` from three numbers.

    Parameters
    ----------
    xyz : Iterable[float]
        The components.

    Returns
    -------
    Vector3D
        The vector.
    """
    from org.hipparchus.geometry.euclidean.threed import Vector3D
    x, y, z = (float(c) for c in xyz)
    return Vector3D(x, y, z)


def array(v: "Vector3D") -> FloatArray:
    """A NumPy array from an Orekit ``Vector3D``.

    Parameters
    ----------
    v : Vector3D
        The vector.

    Returns
    -------
    FloatArray
        The components.
    """
    return np.array([v.getX(), v.getY(), v.getZ()])


def date(epoch: Epoch) -> "AbsoluteDate":
    """An Orekit ``AbsoluteDate`` from an :class:`~analytical_astro_prop.timescales.Epoch`
    (through its UTC calendar date).

    Parameters
    ----------
    epoch : Epoch
        The instant.

    Returns
    -------
    AbsoluteDate
        The same instant.
    """
    from org.orekit.time import AbsoluteDate, TimeScalesFactory
    y, mo, d, h, mi, s = epoch.utc()
    return AbsoluteDate(int(y), int(mo), int(d), int(h), int(mi), float(s), TimeScalesFactory.getUTC())


def state(r: npt.ArrayLike, v: npt.ArrayLike, date: "AbsoluteDate", frame: "Frame", mu: float) -> "SpacecraftState":
    """An Orekit ``SpacecraftState`` at ``r`` (km), ``v`` (km/s) in ``frame`` at ``date``,
    on a Cartesian orbit about a body of ``mu`` (km^3/s^2).

    Parameters
    ----------
    r : npt.ArrayLike
        Position, km.
    v : npt.ArrayLike
        Velocity, km/s.
    date : AbsoluteDate
        The instant, as Orekit has it.
    frame : Frame
        The frame ``r`` and ``v`` are in.
    mu : float
        Gravitational parameter of the central body.

    Returns
    -------
    SpacecraftState
        The state.
    """
    from org.orekit.orbits import CartesianOrbit
    from org.orekit.propagation import SpacecraftState
    from org.orekit.utils import PVCoordinates
    pv = PVCoordinates(vector(to_si(r)), vector(to_si(v)))
    return SpacecraftState(CartesianOrbit(pv, frame, date, float(mu) * 1e9))


def acceleration(force: "ForceModel", s: "SpacecraftState") -> FloatArray:
    """A force model's acceleration (km/s^2) at the ``SpacecraftState`` ``s``.

    Parameters
    ----------
    force : ForceModel
        The force model.
    s : SpacecraftState
        The state.

    Returns
    -------
    FloatArray
        The acceleration, in the state's frame.
    """
    return from_si(array(force.acceleration(s, force.getParameters(s.getDate()))))


def zonal_field(body: Body, degree: int) -> "NormalizedSphericalHarmonicsProvider":
    """An Orekit normalized gravity field provider with ``body``'s zonal harmonics to
    ``degree`` (``C_n0 = -J_n / sqrt(2n + 1)``), for a like-for-like comparison.

    Parameters
    ----------
    body : Body
        The central body.
    degree : int
        Highest zonal degree to keep.

    Returns
    -------
    NormalizedSphericalHarmonicsProvider
        The provider.
    """
    from org.orekit.forces.gravity.potential import GravityFieldFactory, TideSystem
    c_nm = [[0.0] * (n + 1) for n in range(degree + 1)]
    s_nm = [[0.0] * (n + 1) for n in range(degree + 1)]
    c_nm[0][0] = 1.0
    for n, jn in body.zonals(degree).items():
        c_nm[n][0] = -jn / math.sqrt(2 * n + 1)
    # JPype converts the nested lists to Java double[][]
    return GravityFieldFactory.getNormalizedProvider(body.radius * 1e3, body.mu * 1e9,
                                                     TideSystem.UNKNOWN, c_nm, s_nm)


class Reference:
    """Orekit's ``NumericalPropagator`` from an initial state, with ``forces`` (the
    central attraction is the orbit's ``mu``, added by Orekit), Dormand-Prince 8(5,3)
    at tight scalar tolerances, in Cartesian coordinates. With ``stm``, it integrates
    the state transition matrix too."""

    def __init__(self, s0: "SpacecraftState", forces: Iterable["ForceModel"] = (), *, rtol: float = 1e-13,
                 atol_m: float = 1e-7, stm: bool = False) -> None:
        from org.hipparchus.linear import MatrixUtils
        from org.hipparchus.ode.nonstiff import DormandPrince853Integrator
        from org.orekit.orbits import OrbitType
        from org.orekit.propagation.numerical import NumericalPropagator
        from org.orekit.utils import DoubleArrayDictionary
        integrator = DormandPrince853Integrator(1e-6, 300.0, atol_m, rtol)
        self.propagator = NumericalPropagator(integrator)
        self.propagator.setOrbitType(OrbitType.CARTESIAN)
        for f in forces:
            self.propagator.addForceModel(f)
        self.propagator.setInitialState(s0)
        self.frame = s0.getFrame()
        # the initial STM the identity and no parameter columns (Orekit's defaults for null)
        self.harvester = (self.propagator.setupMatricesComputation("stm", MatrixUtils.createRealIdentityMatrix(6),
                                                                    DoubleArrayDictionary()) if stm else None)

    def _state(self, date: "AbsoluteDate") -> tuple["SpacecraftState", FloatArray, FloatArray]:
        s = self.propagator.propagate(date)
        pv = s.getPVCoordinates(self.frame)
        return s, from_si(array(pv.getPosition())), from_si(array(pv.getVelocity()))

    def propagate(self, date: "AbsoluteDate") -> tuple[FloatArray, FloatArray]:
        """``(r, v)`` in km, km/s at ``date``.

        Parameters
        ----------
        date : AbsoluteDate
            The instant, as Orekit has it.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Position and velocity.
        """
        _, r, v = self._state(date)
        return r, v

    def propagate_with_stm(self, date: "AbsoluteDate") -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(r, v, Phi)`` at ``date``, with ``Phi`` the 6 x 6 state transition matrix;
        the reference must have been made with ``stm=True``.

        Parameters
        ----------
        date : AbsoluteDate
            The instant, as Orekit has it.

        Returns
        -------
        tuple[FloatArray, FloatArray, FloatArray]
            Position, velocity and state transition matrix.
        """
        if self.harvester is None:
            raise ValueError("this reference was made without stm=True")
        s, r, v = self._state(date)
        m = self.harvester.getStateTransitionMatrix(s)
        return r, v, np.array([[m.getEntry(i, j) for j in range(6)] for i in range(6)])
