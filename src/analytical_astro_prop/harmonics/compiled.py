"""A field's acceleration and its derivatives as C, behind ``hybrid_variational_compiler`` externs."""

import hashlib
from collections.abc import Callable, Iterable, Sequence
from typing import NoReturn

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt

from analytical_astro_prop.harmonics.evaluation import HESSIAN, THIRD, derivative_tables, harmonic_sum, recursion, vw
from analytical_astro_prop.types import FloatArray


def _layout(lmax: int) -> list[int]:
    """The offset of column ``m`` in an (m outer, n inner) flattening to degree ``L``."""
    return [m * (lmax + 1) - m * (m - 1) // 2 for m in range(lmax + 2)]


def _flat(a_nm: FloatArray, lmax: int) -> list[float]:
    """``A`` (any size) flattened over m outer, n = m..L inner, zero-padded."""
    out = []
    for m in range(lmax + 1):
        for n in range(m, lmax + 1):
            out.append(a_nm[n, m] if n < a_nm.shape[0] and m < a_nm.shape[1] else 0.0)
    return out


def _c_array(name: str, values: Sequence[float] | FloatArray, ctype: str = "double") -> str:
    body = ",".join(repr(float(v)) if ctype == "double" else str(int(v)) for v in values)
    return f"static const {ctype} {name}[{max(len(values), 1)}] = {{{body or '0'}}};"


# The outputs of one coefficient set: the acceleration (3), the Hessian (6) and the third
# derivatives (10), each summed to the degree its level needs (1, 2 or 3).
OUTPUTS = 3 + len(HESSIAN) + len(THIRD)


def _level(j: int) -> int:
    return 1 if j < 3 else 2 if j < 3 + len(HESSIAN) else 3


class CompiledField:
    """C (and NumPy) for the acceleration, Hessian and third derivatives of several
    coefficient sets (a static field and its time terms) at one body-fixed position,
    with one recursion and a per-thread memo of the last position and level."""

    def __init__(self, coefficient_sets: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]], mu: float,
                 radius: float) -> None:
        self.sets = [(np.asarray(c_nm, float), np.asarray(s_nm, float)) for c_nm, s_nm in coefficient_sets]
        self.mu, self.radius = mu, radius
        self.tables = [derivative_tables(c_nm, s_nm, mu, radius) for c_nm, s_nm in self.sets]
        h = hashlib.sha1(repr((mu, radius)).encode())
        for c_nm, s_nm in self.sets:
            h.update(c_nm.tobytes())
            h.update(s_nm.tobytes())
        self.prefix = f"aapg_{h.hexdigest()[:12]}_"
        self._source = None
        self.externs = self._externs()

    def c_source(self) -> str:
        """The C that all the externs share: the tables and the recursion.

        Returns
        -------
        str
            The C text, generated once.
        """
        if self._source is not None:
            return self._source
        prefix = self.prefix
        degrees = [C.shape[0] - 1 for C, _ in self.sets]
        lmaxes = [n + 3 for n in degrees]
        lmax_all = max(lmaxes)
        a, b, c = recursion(lmax_all)
        parts = ["#include <math.h>",
                 "#if defined(_MSC_VER)\n#define AAPG_TLS __declspec(thread)\n#else\n"
                 "#define AAPG_TLS _Thread_local\n#endif",
                 _c_array(f"{prefix}ra", _flat(a, lmax_all)), _c_array(f"{prefix}rb", _flat(b, lmax_all)),
                 _c_array(f"{prefix}rc", c), _c_array(f"{prefix}L", lmaxes, "int")]
        width = 2 * OUTPUTS
        for k, (first, second, third) in enumerate(self.tables):
            lmax = lmaxes[k]
            every = first + second + third
            flat = [_flat(A, lmax) for A, _ in every] + [_flat(B, lmax) for _, B in every]
            inter = [flat[j][i] for i in range(len(flat[0])) for j in range(width)]
            parts.append(_c_array(f"{prefix}tab{k}", inter))
        n_sets = len(self.sets)
        parts.append(f"static const double* const {prefix}tabs[{n_sets}] = {{"
                     + ",".join(f"{prefix}tab{k}" for k in range(n_sets)) + "};")
        parts.append(f"""
static AAPG_TLS double {prefix}last[4] = {{NAN, NAN, NAN, 0.0}};
static AAPG_TLS double {prefix}out[{OUTPUTS * n_sets}];

static void {prefix}eval(double x, double y, double z, int level)
{{
    if ({prefix}last[3] >= level && x == {prefix}last[0] && y == {prefix}last[1] && z == {prefix}last[2]) return;
    const int K = {n_sets}, LR = {lmax_all}, nt = level >= 3 ? {OUTPUTS} : level == 2 ? 9 : 3;
    int Lmax = 0;
    for (int k = 0; k < K; ++k) {{
        int Lk = {prefix}L[k] - 3 + level;
        if (Lk > Lmax) Lmax = Lk;
    }}
    for (int j = 0; j < {OUTPUTS} * K; ++j) {prefix}out[j] = 0.0;
    const double R = {self.radius!r};
    const double r2 = x * x + y * y + z * z, rho = R / r2;
    const double xr = x * rho, yr = y * rho, zr = z * rho, rr = R * rho;
    double Vd = R / sqrt(r2), Wd = 0.0;
    for (int m = 0; m <= Lmax; ++m) {{
        if (m > 0) {{
            const double cm = {prefix}rc[m];
            const double v = cm * (xr * Vd - yr * Wd), w = cm * (xr * Wd + yr * Vd);
            Vd = v; Wd = w;
        }}
        int ir = m * (LR + 1) - m * (m - 1) / 2;
        double V1 = 0.0, W1 = 0.0, V2 = 0.0, W2 = 0.0;
        for (int n = m; n <= Lmax; ++n, ++ir) {{
            double V, W;
            if (n == m) {{ V = Vd; W = Wd; }}
            else {{
                const double an = {prefix}ra[ir] * zr, bn = {prefix}rb[ir] * rr;
                V = an * V1 - bn * V2;
                W = an * W1 - bn * W2;
            }}
            V2 = V1; W2 = W1; V1 = V; W1 = W;
            for (int k = 0; k < K; ++k) {{
                const int Lt = {prefix}L[k], Lk = Lt - 3 + level;
                if (n > Lk) continue;
                const double* t = {prefix}tabs[k] + {2 * OUTPUTS} * (m * (Lt + 1) - m * (m - 1) / 2 + n - m);
                double* o = {prefix}out + {OUTPUTS} * k;
                for (int j = 0; j < nt; ++j) o[j] += t[j] * V + t[{OUTPUTS} + j] * W;
            }}
        }}
    }}
    {prefix}last[0] = x; {prefix}last[1] = y; {prefix}last[2] = z; {prefix}last[3] = level;
}}

static double {prefix}get(double x, double y, double z, int level, int j)
{{
    {prefix}eval(x, y, z, level);
    return {prefix}out[j];
}}""")
        self._source = "\n".join(parts)
        return self._source

    def _py(self, k: int, j: int) -> Callable[[float | FloatArray, float | FloatArray, float | FloatArray], FloatArray]:
        first, second, third = self.tables[k]
        a_nm, b_nm = (first + second + third)[j]
        lmax = a_nm.shape[0] - 1

        def fn(x: float | FloatArray, y: float | FloatArray, z: float | FloatArray) -> FloatArray:
            v_nm, w_nm = vw(x, y, z, self.radius, lmax)
            return harmonic_sum(a_nm, b_nm, v_nm, w_nm)
        return fn

    def _externs(self) -> dict[tuple[int, int], hvc.Extern]:
        """``{(set k, output j): Extern}``, j 0-2 the acceleration, 3-8 the Hessian
        (as :data:`HESSIAN`), 9-18 the third derivatives (as :data:`THIRD`). The
        partials of each are the externs of the next order. The evaluator's C is
        their shared C, emitted once however many of them a graph calls."""
        prefix = self.prefix
        nh = len(HESSIAN)
        index = {}                                       # sorted (i, j[, k]) -> output
        for j, idx in enumerate((*HESSIAN, *THIRD), start=3):
            index[idx] = j
        out = {}
        for k in range(len(self.sets)):
            # the highest order first: the partials name it
            for j in (*range(3 + nh, OUTPUTS), *range(3, 3 + nh), *range(3)):
                level = _level(j)
                name = f"{prefix}{'ahd'[level - 1]}{k}_{j}"
                src = (f"double {name}(double x, double y, double z) "
                       f"{{ return {prefix}get(x, y, z, {level}, {OUTPUTS * k + j}); }}")
                if level < 3:
                    idx = (j,) if j < 3 else HESSIAN[j - 3]
                    nxt = [out[k, index[tuple(sorted((*idx, i)))]] for i in range(3)]
                    partials = (lambda e: lambda g, args: [g.call(x, list(args)) for x in e])(nxt)
                else:
                    partials = _no_fourth_derivatives(name)
                out[k, j] = hvc.Extern(name, 3, self._py(k, j), partials, src, c_shared=self.c_source())
        return out


def _no_fourth_derivatives(name: str) -> Callable[[hvc.Graph, Sequence[int]], Sequence[int]]:
    def partials(graph: hvc.Graph, args: Sequence[int]) -> NoReturn:
        raise NotImplementedError(f"{name}: fourth derivatives of the potential are not provided")
    return partials
