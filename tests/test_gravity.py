"""Gravity fields: the derivative tables against differences of the potential, the
compiled kernels against NumPy, the file readers on files written from a known
field, and the field in a propagation."""

import bz2
import gzip

import numpy as np
import pytest

from analytical_astro_prop import EARTH, Gravity, gravity as G
from analytical_astro_prop.frames import EarthOrientation
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch
from tests.gravity_files import AE, MU, N, all_files, random_field, unix_compress

POINTS = [np.array(p) for p in ([5000.0, -3000.0, 4200.0], [10.0, 20.0, 6900.0],
                                [-7100.0, 0.5, -30.0], [20000.0, 30000.0, -15000.0])]


@pytest.fixture(scope="module")
def field():
    C, S = random_field(5)
    return G.Field(MU * 1e-9, AE * 1e-3, C, S)


def test_acceleration_is_the_gradient_and_the_hessian_its_jacobian(field):
    for r in POINTS:
        h = 0.05 * np.linalg.norm(r) / 7000          # km: well above the sum's round-off
        U = lambda p: G.potential(field, p)
        grad = np.array([(U(r + h * d) - U(r - h * d)) / (2 * h) for d in np.eye(3)])
        a = G.acceleration(field, r)
        assert a == pytest.approx(grad, rel=1e-8, abs=1e-9 * np.abs(a).max())
        fd = np.array([(G.acceleration(field, r + h * d) - G.acceleration(field, r - h * d)) / (2 * h)
                       for d in np.eye(3)]).T
        H = G.hessian(field, r)
        assert H == pytest.approx(fd, rel=1e-7, abs=1e-8 * np.abs(H).max())
        assert np.trace(H) == pytest.approx(0.0, abs=1e-12 * np.abs(H).max())     # Laplace
        fd = np.array([(G.hessian(field, r + h * d) - G.hessian(field, r - h * d)) / (2 * h)
                       for d in np.eye(3)]).transpose(1, 2, 0)
        T = G.third(field, r)
        assert T == pytest.approx(fd, rel=1e-6, abs=1e-7 * np.abs(T).max())
        assert np.einsum("iik->k", T) == pytest.approx(np.zeros(3), abs=1e-12 * np.abs(T).max())


def test_compiled_third_derivatives(field):
    """The externs' partials, twice: the compiled third derivatives against NumPy's."""
    import hybrid_variational_compiler as hvc
    from analytical_astro_prop.propagation import STATES, Model
    m = Model()
    g = m.graph
    acc = G.GravityField(field, orientation=None).on_graph(m)
    hess = g.jacobian(acc, list(STATES[:3]))
    rows = [hess[i][j] for i in range(3) for j in range(3)]
    kernels = hvc.System(g, list(STATES), rows[:6], name="test_third").compile()
    for r in POINTS:
        x = np.concatenate([r, [1.0, 2.0, 3.0]])
        T = G.third(field, r)
        assert kernels.rhs(0.0, x, None) == pytest.approx(G.hessian(field, r).ravel()[:6], rel=1e-13)
        J = kernels.jacobian(0.0, x, None)[:, :3]
        assert J == pytest.approx(T.reshape(9, 3)[:6], rel=1e-12, abs=1e-14 * np.abs(T).max())


def test_point_mass_and_j2_in_closed_form():
    C = np.zeros((3, 3))
    C[0, 0], C[2, 0] = 1.0, -EARTH.J[2] / np.sqrt(5)
    f = G.Field(EARTH.mu, EARTH.radius, C, np.zeros((3, 3)))
    import sympy as sp
    X = sp.symbols("x y z", real=True)
    exact = sp.lambdify(X, list(Gravity(EARTH.mu, EARTH.radius, {2: EARTH.J[2]}).acceleration(sp.Matrix(X))))
    for r in POINTS:
        assert G.acceleration(f, r) == pytest.approx(np.array(exact(*r)), rel=1e-14)


@pytest.mark.data
def test_compiled_kernels_match_numpy_with_time_terms():
    f = G.eigen6s(20)
    epoch = Epoch.from_utc(2026, 7, 4, 3)
    gf = G.GravityField(f)
    prop = Propagator([gf], epoch=epoch, name="test_eigen20")
    eo = EarthOrientation()
    for t in (0.0, 5000.0, 30000.0):
        M = eo.gcrf_to_itrf(epoch + t)
        for r in POINTS:
            a = M.T @ G.acceleration(gf.field, M @ r, epoch + t)
            assert prop.acceleration(t, r) == pytest.approx(a, rel=1e-13, abs=1e-15 * np.abs(a).max())
            H = M.T @ G.hessian(gf.field, M @ r, epoch + t) @ M
            J = prop.jacobian(t, r, [1.0, 7.0, 0.5])[3:, :3]
            assert J == pytest.approx(H, rel=1e-12, abs=1e-14 * np.abs(H).max())


@pytest.mark.data
def test_stm_of_a_time_dependent_field_is_symplectic():
    epoch = Epoch.from_utc(2026, 7, 4, 3)
    prop = Propagator([G.GravityField(G.eigen6s(12))], epoch=epoch, name="test_eigen12")
    _, _, phi = prop.propagate(0.0, [6778.0, 100.0, -50.0], [0.1, 4.7, 6.0], 1.5 * 86400, stm=True,
                               rtol=1e-13, atol=1e-11)
    J = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
    assert phi.T @ J @ phi == pytest.approx(J, abs=1e-7 * np.abs(phi).max() ** 2)


def test_readers_give_back_the_field(tmp_path):
    files, (C, S, dC, dS, aC, aS) = all_files(tmp_path)
    for name in ("test.gfc", "test.gfc.gz", "test.gfc.Z", "test2.gfc", "eigen_test_coef",
                 "eigen_unnorm_coef", "egm96_to12_test", "sha.test", "grim5_test"):
        f = G.read(files[name])
        assert f.degree == N, name
        static = f.coefficients()
        if name.startswith("test2"):
            continue
        assert static[0] == pytest.approx(C, abs=1e-20, rel=1e-13), name
        assert static[1] == pytest.approx(S, abs=1e-20, rel=1e-13), name
    assert G.read(files["test.gfc"]).tide_system == "tide_free"
    assert (G.read(files["sha.test"]).mu, G.read(files["sha.test"]).radius) == (MU * 1e-9, AE * 1e-3)


def test_icgem_time_terms(tmp_path):
    files, (C, S, dC, dS, aC, aS) = all_files(tmp_path)
    f = G.read(files["test.gfc"])
    t0 = Epoch.tai(53371, 43200.0 - 32.184)              # 2005-01-01T12:00 TT
    e = t0 + 3.3 * G.JULIAN_YEAR
    Ce, Se = f.coefficients(e)
    w = 2 * np.pi * 3.3
    expect = C[:5, :5] + 3.3 * dC[:5, :5] + np.cos(w) * aC[:5, :5] - np.sin(w) * aS[:5, :5]
    assert Ce[:5, :5] == pytest.approx(expect, abs=1e-20)
    f2 = G.read(files["test2.gfc"])
    # two pieces, 2025 and 2026 (from 0h TT), each with its trend from its own start
    before, after = G._tt(2025, 12, 31, 86399.0), G._tt(2026, 1, 1, 1.0)
    assert f2.coefficients(before)[0][2, 0] == pytest.approx(
        C[2, 0] + dC[2, 0] * (365 * 86400 - 1) / G.JULIAN_YEAR, abs=1e-20)
    assert f2.coefficients(after)[0][2, 0] == pytest.approx(
        C[2, 0] + 1e-9 + dC[2, 0] / G.JULIAN_YEAR, abs=1e-20)
    assert len(f2.breakpoints()) == 3


def test_compression():
    blob = bytes(np.random.default_rng(0).integers(0, 40, 200000, dtype=np.uint8)) + b"ab" * 50000
    assert G.unix_decompress(unix_compress(blob)) == blob
    assert G._open_bytes(gzip.compress(blob)) == blob
    assert G._open_bytes(bz2.compress(blob)) == blob


@pytest.mark.data
def test_segments_end_where_pieces_of_the_field_change(tmp_path):
    """An ICGEM 2.0 field in two yearly pieces: the propagator cuts its segments at
    the change, and the compiled acceleration follows the right piece on each side."""
    files, _ = all_files(tmp_path)
    f = G.read(files["test2.gfc"])
    epoch = Epoch.from_utc(2025, 12, 31, 20)
    prop = Propagator([G.GravityField(f, orientation=None)], epoch=epoch, name="test_icgem2_pieces")
    change = G._tt(2026, 1, 1, 0.0) - epoch
    assert prop.segment(change - 1.0)[1] == change
    assert prop.segment(change + 1.0)[0] == change
    r = POINTS[0]
    for t in (change - 60.0, change + 60.0):
        a = G.acceleration(prop.forces[0].field, r, epoch + t)
        assert prop.acceleration(t, r) == pytest.approx(a, rel=1e-14, abs=1e-16 * np.abs(a).max())
    jump = G.acceleration(f, r, epoch + change + 1e-3) - G.acceleration(f, r, epoch + change - 1e-3)
    assert np.abs(jump).max() > 1e-14         # the pieces do differ
    _, _, phi = prop.propagate(0.0, [6778.0, 100.0, -50.0], [0.1, 4.7, 6.0], 8 * 3600.0, stm=True)
    assert np.isfinite(phi).all()
