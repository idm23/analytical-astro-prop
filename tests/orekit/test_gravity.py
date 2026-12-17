"""Gravity fields against Orekit: its readers on the same files (every format, and
compressed), EIGEN-6S with its time-variable terms, the Holmes-Featherstone
acceleration, and propagation with the state transition matrix.

Coefficients agree to round-off (time terms included), accelerations to about
2e-13 of the perturbation, and six hours of LEO propagation to under a micrometre,
with the state transition matrices to 1e-10.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest

from analytical_astro_prop import gravity, orekit
from analytical_astro_prop.harmonics.files import tt_epoch
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray
from tests.gravity_files import N, all_files

if TYPE_CHECKING:
    from org.orekit.forces import ForceModel
    from org.orekit.forces.gravity.potential import (
        NormalizedSphericalHarmonicsProvider,
        PotentialCoefficientsReader,
        RawSphericalHarmonicsProvider,
    )
    from org.orekit.frames import Frame

pytestmark = pytest.mark.orekit

DATES = [Epoch.from_utc(*d) for d in ((1997, 3, 1, 4), (2005, 1, 1, 12), (2025, 6, 30, 23, 59, 30),
                                      (2025, 12, 31, 23, 59, 59), (2026, 1, 1, 0, 0, 1),
                                      (2026, 12, 1, 6), (2026, 12, 31, 23, 59))]


@dataclass(frozen=True)
class _Orekit:
    itrf: "Frame"
    gcrf: "Frame"


@pytest.fixture(scope="module")
def ok(jvm: None) -> _Orekit:
    """Orekit's inertial and Earth-fixed frames."""
    from org.orekit.frames import FramesFactory
    from org.orekit.utils import IERSConventions
    return _Orekit(itrf=FramesFactory.getITRF(IERSConventions.IERS_2010, True), gcrf=FramesFactory.getGCRF())


def _orekit_read(path: Path, reader: "PotentialCoefficientsReader") -> "RawSphericalHarmonicsProvider":
    from java.io import File
    from org.orekit.data import DataSource, GzipFilter, UnixCompressFilter
    source = DataSource(File(str(path)))
    if path.suffix == ".gz":
        source = GzipFilter().filter(source)
    elif path.suffix == ".Z":
        source = UnixCompressFilter().filter(source)
    stream = source.getOpener().openStreamOnce()
    try:
        reader.loadData(stream, path.name)
    finally:
        stream.close()
    return reader.getProvider(True, N, N)


def _readers() -> dict[str, Callable[[], "PotentialCoefficientsReader"]]:
    from org.orekit.forces.gravity.potential import (
        EGMFormatReader,
        GRGSFormatReader,
        ICGEMFormatReader,
        SHAFormatReader,
        SHMFormatReader,
    )
    return {".gfc": lambda: ICGEMFormatReader(".*", True), "_coef": lambda: SHMFormatReader(".*", True),
            "egm": lambda: EGMFormatReader(".*", True), "sha": lambda: SHAFormatReader(".*", True),
            "grim": lambda: GRGSFormatReader(".*", True)}


def _same_coefficients(field: gravity.Field,
                       provider: "NormalizedSphericalHarmonicsProvider | RawSphericalHarmonicsProvider", epoch: Epoch,
                       degree: int) -> None:
    from org.orekit.forces.gravity.potential import NormalizedSphericalHarmonicsProvider
    h = provider.onDate(orekit.date(epoch))
    if isinstance(h, NormalizedSphericalHarmonicsProvider.NormalizedSphericalHarmonics):
        cnm, snm = h.getNormalizedCnm, h.getNormalizedSnm
    else:                                   # a reader's provider, asked for normalized
        cnm, snm = h.getRawCnm, h.getRawSnm
    c_nm, s_nm = field.coefficients(epoch)
    for n in range(degree + 1):
        for m in range(n + 1):
            assert c_nm[n, m] == pytest.approx(cnm(n, m), rel=1e-14, abs=1e-24), (n, m, epoch)
            assert s_nm[n, m] == pytest.approx(snm(n, m), rel=1e-14, abs=1e-24), (n, m, epoch)


def test_every_format_reads_as_orekit_reads_it(ok: _Orekit, tmp_path: Path) -> None:
    """Every file format gives the coefficients Orekit's reader gives."""
    files, _ = all_files(tmp_path)
    readers = _readers()
    for name, path in files.items():
        key = next(k for k in readers if k in name)
        provider = _orekit_read(path, readers[key]())
        field = gravity.read(path)
        assert field.mu * 1e9 == pytest.approx(provider.getMu(), rel=1e-15), name
        assert field.radius * 1e3 == pytest.approx(provider.getAe(), rel=1e-15), name
        assert field.tide_system == {"TIDE_FREE": "tide_free", "ZERO_TIDE": "zero_tide",
                                     "UNKNOWN": "unknown"}[provider.getTideSystem().toString()], name
        for epoch in DATES:
            if name == "test2.gfc" and not tt_epoch(2025, 1, 1, 0.0) <= epoch < tt_epoch(2027, 1, 1, 0.0):
                continue            # outside its pieces Orekit has no field
            _same_coefficients(field, provider, epoch, N)


def test_eigen6s_time_variable_coefficients(ok: _Orekit) -> None:
    """EIGEN-6S's time-dependent coefficients match Orekit's at random dates."""
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    provider = GravityFieldFactory.getNormalizedProvider(60, 60)
    field = gravity.eigen6s(60)
    assert (field.mu * 1e9, field.radius * 1e3) == (provider.getMu(), provider.getAe())
    for epoch in DATES:
        _same_coefficients(field, provider, epoch, 60)


def _orekit_acceleration(ok: _Orekit, hf: "ForceModel", r_itrf: FloatArray, epoch: Epoch, mu: float) -> FloatArray:
    d = orekit.date(epoch)
    r = orekit.array(ok.itrf.getTransformTo(ok.gcrf, d).transformPosition(orekit.vector(r_itrf * 1e3))) * 1e-3
    a = orekit.acceleration(hf, orekit.state(r, [0.0, 0.0, 7.0], d, ok.gcrf, mu))
    return orekit.array(ok.gcrf.getTransformTo(ok.itrf, d).transformVector(orekit.vector(a)))


def test_acceleration_matches_holmes_featherstone(ok: _Orekit) -> None:
    """Without the central term (Orekit adds it separately), at random points from
    150 km up to GEO, on dates where the time-variable terms differ."""
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    degree = 40
    hf = HolmesFeatherstoneAttractionModel(ok.itrf, GravityFieldFactory.getNormalizedProvider(degree, degree))
    field = gravity.eigen6s(degree)
    c_nm = field.C.copy()
    c_nm[0, 0] = 0.0
    perturbation = replace(field, C=c_nm)
    rng = np.random.default_rng(3)
    for k in range(40):
        u = rng.normal(size=3)
        r = u / np.linalg.norm(u) * rng.uniform(field.radius + 150, 45000)
        epoch = DATES[k % len(DATES)]
        a = gravity.acceleration(perturbation, r, epoch)
        a_ref = _orekit_acceleration(ok, hf, r, epoch, field.mu)
        assert np.abs(a - a_ref).max() < 5e-13 * np.abs(a_ref).max()


@pytest.mark.parametrize("degree", [8, 30])
def test_propagation_with_the_stm(ok: _Orekit, degree: int) -> None:
    """Six hours across a UTC midnight in the full field (and the Earth's rotation)
    against Orekit's numerical propagator with Holmes-Featherstone, at tolerances
    where both integrators agree."""
    from org.orekit.forces.gravity import HolmesFeatherstoneAttractionModel
    from org.orekit.forces.gravity.potential import GravityFieldFactory
    epoch = Epoch.from_utc(2026, 12, 1, 21)
    d = orekit.date(epoch)
    field = gravity.eigen6s(degree)
    hf = HolmesFeatherstoneAttractionModel(ok.itrf, GravityFieldFactory.getNormalizedProvider(degree, degree))
    r0, v0 = np.array([6778.0, 100.0, -50.0]), np.array([0.1, 4.7, 6.0])
    duration = 6 * 3600.0
    ref = orekit.Reference(orekit.state(r0, v0, d, ok.gcrf, field.mu), [hf], rtol=1e-14, atol_m=1e-9, stm=True)
    r_ref, v_ref, phi_ref = ref.propagate_with_stm(d.shiftedBy(duration))
    prop = Propagator([gravity.GravityField(field)], epoch=epoch, name=f"test_eigen{degree}")
    r, v, phi = prop.propagate(0.0, r0, v0, duration, stm=True, rtol=1e-14, atol=1e-13)
    assert np.linalg.norm(r - r_ref) < 1e-8           # km: 0.2 and 0.6 um measured
    assert np.linalg.norm(v - v_ref) < 1e-11          # km/s
    assert np.abs(phi - phi_ref).max() < 1e-9 * np.abs(phi_ref).max()
