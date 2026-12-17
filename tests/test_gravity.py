"""Gravity fields: the derivative tables against differences of the potential, the
compiled kernels against NumPy, the file readers on files written from a known
field, and the field in a propagation."""

import bz2
import gzip
from pathlib import Path

import numpy as np
import pytest

from analytical_astro_prop import EARTH, Gravity, gravity
from analytical_astro_prop.frames import EarthOrientation
from analytical_astro_prop.harmonics.compression import open_bytes, unix_decompress
from analytical_astro_prop.harmonics.files import tt_epoch
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray
from tests.gravity_files import AE, MU, N, all_files, random_field, unix_compress

POINTS = [np.array(p) for p in ([5000.0, -3000.0, 4200.0], [10.0, 20.0, 6900.0],
                                [-7100.0, 0.5, -30.0], [20000.0, 30000.0, -15000.0])]


@pytest.fixture(scope="module")
def field() -> gravity.Field:
    """A random field, the same for every test."""
    c_nm, s_nm = random_field(5)
    return gravity.Field(MU * 1e-9, AE * 1e-3, c_nm, s_nm)


def test_acceleration_is_the_gradient_and_the_hessian_its_jacobian(field: gravity.Field) -> None:
    """Each derivative of the potential matches differences of the one before it."""
    for r in POINTS:
        h = 0.05 * np.linalg.norm(r) / 7000          # km: well above the sum's round-off

        def potential(p: FloatArray) -> FloatArray:
            return gravity.potential(field, p)
        grad = np.array([(potential(r + h * d) - potential(r - h * d)) / (2 * h) for d in np.eye(3)])
        a = gravity.acceleration(field, r)
        assert a == pytest.approx(grad, rel=1e-8, abs=1e-9 * np.abs(a).max())
        fd = np.array([(gravity.acceleration(field, r + h * d) - gravity.acceleration(field, r - h * d)) / (2 * h)
                       for d in np.eye(3)]).T
        hess = gravity.hessian(field, r)
        assert pytest.approx(fd, rel=1e-7, abs=1e-8 * np.abs(hess).max()) == hess
        assert np.trace(hess) == pytest.approx(0.0, abs=1e-12 * np.abs(hess).max())     # Laplace
        fd = np.array([(gravity.hessian(field, r + h * d) - gravity.hessian(field, r - h * d)) / (2 * h)
                       for d in np.eye(3)]).transpose(1, 2, 0)
        third = gravity.third(field, r)
        assert pytest.approx(fd, rel=1e-6, abs=1e-7 * np.abs(third).max()) == third
        assert np.einsum("iik->k", third) == pytest.approx(np.zeros(3), abs=1e-12 * np.abs(third).max())


def test_compiled_third_derivatives(field: gravity.Field) -> None:
    """The externs' partials, twice: the compiled third derivatives against NumPy's."""
    import hybrid_variational_compiler as hvc

    from analytical_astro_prop.propagation import STATES, Model
    m = Model()
    g = m.graph
    acc = gravity.GravityField(field, orientation=None).on_graph(m)
    hess = g.jacobian(acc, list(STATES[:3]))
    rows = [hess[i][j] for i in range(3) for j in range(3)]
    kernels = hvc.System(g, list(STATES), rows[:6], name="test_third").compile()
    for r in POINTS:
        x = np.concatenate([r, [1.0, 2.0, 3.0]])
        third = gravity.third(field, r)
        assert kernels.rhs(0.0, x, None) == pytest.approx(gravity.hessian(field, r).ravel()[:6], rel=1e-13)
        jac = kernels.jacobian(0.0, x, None)[:, :3]
        assert pytest.approx(third.reshape(9, 3)[:6], rel=1e-12, abs=1e-14 * np.abs(third).max()) == jac


def test_point_mass_and_j2_in_closed_form() -> None:
    """A field with only C00 and C20 gives the closed-form acceleration."""
    c_nm = np.zeros((3, 3))
    c_nm[0, 0], c_nm[2, 0] = 1.0, -EARTH.J[2] / np.sqrt(5)
    f = gravity.Field(EARTH.mu, EARTH.radius, c_nm, np.zeros((3, 3)))
    import sympy as sp
    xyz = sp.symbols("x y z", real=True)
    exact = sp.lambdify(xyz, Gravity(EARTH.mu, EARTH.radius, {2: EARTH.J[2]}).acceleration(sp.Matrix(xyz)).flat())
    for r in POINTS:
        assert gravity.acceleration(f, r) == pytest.approx(np.array(exact(*r)), rel=1e-14)


@pytest.mark.data
def test_compiled_kernels_match_numpy_with_time_terms() -> None:
    """The compiled acceleration and Hessian match NumPy for a time-dependent field."""
    f = gravity.eigen6s(20)
    epoch = Epoch.from_utc(2026, 7, 4, 3)
    gf = gravity.GravityField(f)
    prop = Propagator([gf], epoch=epoch, name="test_eigen20")
    eo = EarthOrientation()
    for t in (0.0, 5000.0, 30000.0):
        rotation = eo.gcrf_to_itrf(epoch + t)
        for r in POINTS:
            a = rotation.T @ gravity.acceleration(gf.field, rotation @ r, epoch + t)
            assert prop.acceleration(t, r) == pytest.approx(a, rel=1e-13, abs=1e-15 * np.abs(a).max())
            hess = rotation.T @ gravity.hessian(gf.field, rotation @ r, epoch + t) @ rotation
            jac = prop.jacobian(t, r, [1.0, 7.0, 0.5])[3:, :3]
            assert pytest.approx(hess, rel=1e-12, abs=1e-14 * np.abs(hess).max()) == jac


@pytest.mark.data
def test_stm_of_a_time_dependent_field_is_symplectic() -> None:
    """The state transition matrix stays symplectic under a time-dependent field."""
    epoch = Epoch.from_utc(2026, 7, 4, 3)
    prop = Propagator([gravity.GravityField(gravity.eigen6s(12))], epoch=epoch, name="test_eigen12")
    _, _, phi = prop.propagate(0.0, [6778.0, 100.0, -50.0], [0.1, 4.7, 6.0], 1.5 * 86400, stm=True,
                               rtol=1e-13, atol=1e-11)
    jac = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    assert phi.T @ jac @ phi == pytest.approx(jac, abs=1e-7 * np.abs(phi).max() ** 2)


def test_readers_give_back_the_field(tmp_path: Path) -> None:
    """Every reader returns the coefficients its file was written from."""
    files, (c_nm, s_nm, _d_c, _d_s, _a_c, _a_s) = all_files(tmp_path)
    for name in ("test.gfc", "test.gfc.gz", "test.gfc.Z", "test2.gfc", "eigen_test_coef",
                 "eigen_unnorm_coef", "egm96_to12_test", "sha.test", "grim5_test"):
        f = gravity.read(files[name])
        assert f.degree == N, name
        static = f.coefficients()
        if name.startswith("test2"):
            continue
        assert static[0] == pytest.approx(c_nm, abs=1e-20, rel=1e-13), name
        assert static[1] == pytest.approx(s_nm, abs=1e-20, rel=1e-13), name
    assert gravity.read(files["test.gfc"]).tide_system == "tide_free"
    assert (gravity.read(files["sha.test"]).mu, gravity.read(files["sha.test"]).radius) == (MU * 1e-9, AE * 1e-3)


def test_icgem_time_terms(tmp_path: Path) -> None:
    """ICGEM trends, periodic terms and dated pieces apply at the right times."""
    files, (c_nm, _s_nm, d_c, _d_s, a_c, a_s) = all_files(tmp_path)
    f = gravity.read(files["test.gfc"])
    t0 = Epoch.tai(53371, 43200.0 - 32.184)              # 2005-01-01T12:00 TT
    e = t0 + 3.3 * gravity.JULIAN_YEAR
    c_e, _s_e = f.coefficients(e)
    w = 2 * np.pi * 3.3
    expect = c_nm[:5, :5] + 3.3 * d_c[:5, :5] + np.cos(w) * a_c[:5, :5] - np.sin(w) * a_s[:5, :5]
    assert c_e[:5, :5] == pytest.approx(expect, abs=1e-20)
    f2 = gravity.read(files["test2.gfc"])
    # two pieces, 2025 and 2026 (from 0h TT), each with its trend from its own start
    before, after = tt_epoch(2025, 12, 31, 86399.0), tt_epoch(2026, 1, 1, 1.0)
    assert f2.coefficients(before)[0][2, 0] == pytest.approx(
        c_nm[2, 0] + d_c[2, 0] * (365 * 86400 - 1) / gravity.JULIAN_YEAR, abs=1e-20)
    assert f2.coefficients(after)[0][2, 0] == pytest.approx(
        c_nm[2, 0] + 1e-9 + d_c[2, 0] / gravity.JULIAN_YEAR, abs=1e-20)
    assert len(f2.breakpoints()) == 3


def test_compression() -> None:
    """Each kind of compressed data decompresses to the original."""
    blob = bytes(np.random.default_rng(0).integers(0, 40, 200000, dtype=np.uint8)) + b"ab" * 50000
    assert unix_decompress(unix_compress(blob)) == blob
    assert open_bytes(gzip.compress(blob)) == blob
    assert open_bytes(bz2.compress(blob)) == blob


@pytest.mark.data
def test_segments_end_where_pieces_of_the_field_change(tmp_path: Path) -> None:
    """An ICGEM 2.0 field in two yearly pieces: the propagator cuts its segments at
    the change, and the compiled acceleration follows the right piece on each side."""
    files, _ = all_files(tmp_path)
    f = gravity.read(files["test2.gfc"])
    epoch = Epoch.from_utc(2025, 12, 31, 20)
    force = gravity.GravityField(f, orientation=None)
    prop = Propagator([force], epoch=epoch, name="test_icgem2_pieces")
    change = tt_epoch(2026, 1, 1, 0.0) - epoch
    assert prop.segment(change - 1.0)[1] == change
    assert prop.segment(change + 1.0)[0] == change
    r = POINTS[0]
    for t in (change - 60.0, change + 60.0):
        a = gravity.acceleration(force.field, r, epoch + t)
        assert prop.acceleration(t, r) == pytest.approx(a, rel=1e-14, abs=1e-16 * np.abs(a).max())
    jump = gravity.acceleration(f, r, epoch + change + 1e-3) - gravity.acceleration(f, r, epoch + change - 1e-3)
    assert np.abs(jump).max() > 1e-14         # the pieces do differ
    _, _, phi = prop.propagate(0.0, [6778.0, 100.0, -50.0], [0.1, 4.7, 6.0], 8 * 3600.0, stm=True)
    assert np.isfinite(phi).all()
