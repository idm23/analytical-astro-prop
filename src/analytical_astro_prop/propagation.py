"""Numerical propagation: the equations of motion compiled with their variational equations.

A :class:`Propagator` sums force models on one
:class:`~hybrid_variational_compiler.Graph`, as Cartesian equations of motion in the
GCRF

    r' = v,    v' = sum of the forces' accelerations (t, r, v)

in km and s (``t`` in seconds since the propagator's ``epoch``), and compiles them with
``hybrid_variational_compiler``: the rates, their exact Jacobian, and the state
transition matrix's equations, integrated in C by ``fast_numerical_integration``.

The same forces propagate in orbital elements too (``coordinates``): modified
equinoctial ``(p, f, g, h, k, L)`` or Keplerian ``(a, e, i, raan, argp, nu)``, by Gauss's
variational equations (:mod:`analytical_astro_prop.dynamics`). The central body's point
mass is then integrated in closed form (only ``L`` or ``nu`` moves under it), and the
forces give the rest, the perturbing acceleration, evaluated at the position and
velocity of the elements: a force whose acceleration includes the point mass (a
:class:`~analytical_astro_prop.forces.Gravity`, a central
:class:`~analytical_astro_prop.gravity.GravityField`) records only the rest, through
:meth:`Model.central`, so the same forces serve in every coordinate system.

With ``averaged`` the elements are mean elements and their rates are averaged over one
revolution: the state's angle is the mean longitude ``lam`` (or the mean anomaly ``M``),
which turns uniformly in time, and each rate is the mean of Gauss's equations over the
revolution centred on now, ``lam + s`` for ``s`` in ``[-pi, pi]``, along the Keplerian
orbit of the mean elements, each force taken at the time the orbit passes,
``t + s / n``: a first-order average (Danielson et al. 1995, the semianalytic satellite
theory), evaluated by Gauss-Legendre quadrature in C
(:meth:`hybrid_variational_compiler.Graph.quadrature`). The mean angle advances at
``n`` plus the mean of its perturbation. A force's kinks are averaged over, not events;
the quadrature converges more slowly across them. The resonances of the Earth's rotation
with the orbit are not singled out: the forces turn with the Earth as the orbit is flown
over the window.

A force model is any object with ``on_graph(model)``, which records its acceleration on
``model.graph`` and returns it as three step ids. A :class:`Model` gives it the steps
of time, position and velocity, the epoch, and *segment data*: quantities that a
force needs as functions of time (Earth orientation, ephemerides) enter the
equations as parameters that hold polynomial coefficients over one segment of the
propagation. The propagation is split into segments at 0h UTC, and each segment
gets its own coefficients. Inside a segment the quantities are polynomials in
``t``, so their time derivatives are exact too.
"""

import math
from functools import cached_property

import numpy as np
import sympy as sp

import hybrid_variational_compiler as hvc
from analytical_astro_prop.dynamics import gauss_equinoctial, gauss_keplerian
from analytical_astro_prop.elements import (cartesian_to_equinoctial, cartesian_to_keplerian,
                                            equinoctial_frame, equinoctial_to_cartesian,
                                            keplerian_to_cartesian, perifocal_axes,
                                            symbolic_equinoctial_to_cartesian,
                                            symbolic_keplerian_to_cartesian)
from analytical_astro_prop.kepler import (ECCENTRIC_ANOMALY, ECCENTRIC_LONGITUDE, mean_anomaly,
                                          mean_from_true, mean_longitude, true_anomaly,
                                          true_from_mean, true_longitude)
from analytical_astro_prop.timescales import Epoch, _civil_from_days

STATES = ("x", "y", "z", "vx", "vy", "vz")
# the state's names in each coordinate system
COORDINATES = {
    "cartesian": STATES,
    "equinoctial": ("p", "f", "g", "h", "k", "L"),
    "keplerian": ("a", "e", "i", "raan", "argp", "nu"),
}
# the mean elements' names, for averaged propagation
MEAN_COORDINATES = {
    "equinoctial": ("p", "f", "g", "h", "k", "lam"),
    "keplerian": ("a", "e", "i", "raan", "argp", "M"),
}
_AVERAGE = "_average_s"            # the input the averages bind: the offset in mean angle


def _orbit(coordinates, elements, mu):
    """Position, velocity and the radial / transverse / normal unit vectors (SymPy) of
    the orbit with these elements."""
    if coordinates == "equinoctial":
        p, f, g, h, k, L = elements
        pos, vel = symbolic_equinoctial_to_cartesian(p, f, g, h, k, L, mu)
        fh, gh, wh = equinoctial_frame(h, k)
        return pos, vel, (sp.cos(L) * fh + sp.sin(L) * gh, -sp.sin(L) * fh + sp.cos(L) * gh, wh)
    a, e, i, raan, argp, nu = elements
    pos, vel = symbolic_keplerian_to_cartesian(a, e, i, raan, argp, nu, mu)
    P, Q, W = perifocal_axes(i, raan, argp)
    return pos, vel, (sp.cos(nu) * P + sp.sin(nu) * Q, -sp.sin(nu) * P + sp.cos(nu) * Q, W)


def chebyshev(graph, coeffs, u):
    """``sum_k c_k T_k(u)`` on ``graph`` by Clenshaw's recurrence (step ids)."""
    g = graph
    b1 = b2 = g.zero
    two_u = g.mul(g.const(2.0), u)
    for c in reversed(coeffs[1:]):
        b1, b2 = g.add(g.sub(g.mul(two_u, b1), b2), c), b1
    return g.add(g.sub(g.mul(u, b1), b2), coeffs[0])


def chebyshev_fit(fn, a, b, degree):
    """Chebyshev coefficients (in ``u = (2t - a - b) / (b - a)``) of the interpolant of
    ``fn`` (vectorized in ``t``) at the ``degree + 1`` Chebyshev nodes of ``[a, b]``."""
    n = degree + 1
    k = np.arange(n)
    u = np.cos(np.pi * (k + 0.5) / n)
    t = (a + b) / 2 + (b - a) / 2 * u
    y = np.atleast_2d(fn(t))                    # (quantities, nodes)
    T = np.cos(np.outer(np.arange(n), np.pi * (k + 0.5) / n))    # T_j(u_k)
    c = 2.0 / n * y @ T.T
    c[:, 0] /= 2
    return c


class Model:
    """What a force model records itself with: ``graph``, the steps ``t``, ``r`` and
    ``v``, the ``epoch`` (an :class:`~analytical_astro_prop.timescales.Epoch`, or None)
    and :meth:`segment_data`. ``shared`` caches steps that several forces use (the
    Earth's orientation, say), by key."""

    def __init__(self, epoch=None, split_central=False):
        g = self.graph = hvc.Graph()
        self.epoch = epoch
        self.split_central = split_central
        self.central_mu = None
        self.t = g.input("t")
        x = [g.input(s) for s in STATES]
        self.r, self.v = x[:3], x[3:]
        self.params = []
        self.providers = []
        self.shared = {}
        self.breakpoints = set()
        self.partitions = []
        self.events = []
        self._u = None

    def central(self, mu):
        """Called by a force model whose acceleration includes the central body's point
        mass ``mu``: true when the propagator integrates that point mass itself (in
        orbital elements), and the force is to record only the rest."""
        if not self.split_central:
            return False
        if self.central_mu is not None and float(self.central_mu) != float(mu):
            raise ValueError(f"two central point masses: {self.central_mu} and {mu}")
        self.central_mu = mu
        return True

    def add_event(self, guard):
        """Restart the integration where ``guard`` (a step) crosses zero: where a force
        is continuous but not smooth (a kink in a density table, say), so that the
        integrator keeps its order. The state transition matrix passes unchanged."""
        self.events.append(hvc.Event(guard=int(guard), name=f"kink{len(self.events)}"))

    def add_breakpoint(self, t):
        """Also end segments at ``t`` (seconds since the epoch), where some segment data
        jumps."""
        self.breakpoints.add(float(t))

    def add_partition(self, cell):
        """Also end segments where the cells of a partition of time do: ``cell(t)``
        returns the cell ``(t_a, t_b)`` holding ``t`` (seconds since the epoch,
        ``t_a <= t < t_b``), such as an ephemeris's chunk."""
        self.partitions.append(cell)

    def segment_data(self, name, n, provide):
        """``n`` parameters named ``name0 ..``, filled for each segment by
        ``provide(t_a, t_b)`` (seconds since the epoch; returns ``n`` numbers).
        Returns their step ids."""
        if self.epoch is None:
            raise ValueError(f"{name}: a force that depends on the date needs the propagator's epoch")
        names = [f"{name}{k}" for k in range(n)]
        ids = [self.graph.input(m) for m in names]
        self.params += names
        self.providers.append((len(self.params) - n, n, provide))
        return ids

    def segment_time(self):
        """``u`` in [-1, 1] across the current segment (a step), for Chebyshev series."""
        if self._u is None:
            ta, scale = self.segment_data("_segment", 2, lambda a, b: [a, 2.0 / (b - a)])
            g = self.graph
            self._u = g.sub(g.mul(g.sub(self.t, ta), scale), g.one)
        return self._u

    def series(self, name, fn, degree):
        """A Chebyshev series over each segment fitted to ``fn(epochs_as_seconds)``
        (vectorized in seconds since the epoch, returning ``(q, nodes)`` or
        ``(nodes,)``): ``q`` steps. The fit is exact for polynomials up to ``degree``."""
        u = self.segment_time()
        probe = np.atleast_2d(fn(np.zeros(1)))
        q = probe.shape[0]
        n = degree + 1
        coeffs = self.segment_data(name, q * n,
                                   lambda a, b: chebyshev_fit(fn, a, b, degree).ravel())
        return [chebyshev(self.graph, coeffs[i * n:(i + 1) * n], u) for i in range(q)]

    def values(self, t_a, t_b):
        """The parameters' values over the segment ``[t_a, t_b]``."""
        p = np.zeros(len(self.params))
        for start, n, provide in self.providers:
            p[start:start + n] = provide(t_a, t_b)
        return p


class Propagator:
    """Equations of motion under ``forces``, compiled once (and cached). ``epoch`` is the
    instant ``t = 0``; forces that depend on the date need it.

    ``coordinates`` is ``"cartesian"`` (the default), ``"equinoctial"`` or
    ``"keplerian"`` (:data:`COORDINATES` names the states). In orbital elements the
    central body's ``mu`` comes from the force that holds its point mass, or is given.
    ``averaged`` (in orbital elements) propagates mean elements
    (:data:`MEAN_COORDINATES`), averaging over ``nodes`` Gauss-Legendre points per
    revolution.
    """

    def __init__(self, forces, epoch=None, name="orbit", coordinates="cartesian", mu=None,
                 averaged=False, nodes=32):
        if coordinates not in COORDINATES:
            raise ValueError(f"coordinates are one of {sorted(COORDINATES)}, not {coordinates!r}")
        if averaged and coordinates == "cartesian":
            raise ValueError("averaging is over orbital elements: coordinates 'equinoctial' or 'keplerian'")
        self.forces = list(forces)
        self.coordinates = coordinates
        self.averaged = bool(averaged)
        self.states = MEAN_COORDINATES[coordinates] if averaged else COORDINATES[coordinates]
        m = self.model = Model(epoch, split_central=coordinates != "cartesian")
        g = m.graph
        a = [g.zero] * 3
        for force in self.forces:
            fa = force.on_graph(m)
            a = [g.add(ai, fi) for ai, fi in zip(a, fa)]
        self.graph = g
        self.mu = mu
        if coordinates == "cartesian":
            rates, events = [*m.v, *a], m.events
        else:
            if mu is None:
                if m.central_mu is None:
                    raise ValueError("orbital elements need the central body's mu: a force with "
                                     "its point mass, or mu=")
                mu = self.mu = float(m.central_mu)
            elif m.central_mu is not None and float(m.central_mu) != float(mu):
                raise ValueError(f"mu={mu}, but a force's point mass has {m.central_mu}")
            if averaged:
                rates, events = self._averaged(a, float(mu), int(nodes)), []
            else:
                rates, events = self._gauss(a, float(mu))
        self.system = hvc.System(g, list(self.states), rates, params=m.params, events=events,
                                 name=name)
        self._kernels = None

    def _gauss(self, accel, mu):
        """The rates of the elements: the perturbing acceleration at their position and
        velocity, in the radial / transverse / normal frame, through Gauss's equations."""
        g, m = self.graph, self.model
        el = sp.symbols(self.states, real=True)
        pos, vel, basis = _orbit(self.coordinates, el, mu)
        steps = {s: g.from_sympy(e) for s, e in zip(STATES, [*pos, *vel])}
        guards = [int(e.guard) for e in m.events]
        out = g.substitute(accel + guards, steps)
        accel, guards = out[:3], out[3:]
        D = []
        for e in basis:
            d = g.zero
            for c, x in zip(e, accel):
                d = g.add(d, g.mul(g.from_sympy(c), x))
            D.append(d)
        Ds = sp.symbols("_D_r _D_t _D_n", real=True)
        gauss = gauss_equinoctial if self.coordinates == "equinoctial" else gauss_keplerian
        rates = [g.from_sympy(r, symbols=dict(zip(Ds, D))) for r in gauss(el, mu, Ds)]
        events = [hvc.Event(guard=gd, name=e.name) for gd, e in zip(guards, m.events)]
        return rates, events

    def _averaged(self, accel, mu, nodes):
        """The mean elements' rates: Gauss's equations averaged over the revolution
        centred on now, along the Keplerian orbit of the mean elements, each force at the
        time the orbit passes."""
        g = self.graph
        el = sp.symbols(self.states, real=True)
        s, t, ecc = sp.Symbol(_AVERAGE, real=True), sp.Symbol("t", real=True), sp.Symbol("_ecc", real=True)
        if self.coordinates == "equinoctial":
            p, f, gg, h, k, lam = el
            n = sp.sqrt(mu * (1 - f ** 2 - gg ** 2) ** 3 / p ** 3)
            E = g.call(ECCENTRIC_LONGITUDE, [g.from_sympy(lam + s), g.input("f"), g.input("g")])
            true = true_longitude(ecc, f, gg)
            angle = sp.Symbol("_L", real=True)
            osc = (p, f, gg, h, k, angle)
            mean = mean_longitude(f, gg, angle)
        else:
            a, e, i, raan, argp, M = el
            n = sp.sqrt(mu / a ** 3)
            E = g.call(ECCENTRIC_ANOMALY, [g.from_sympy(M + s), g.input("e")])
            true = true_anomaly(ecc, e)
            angle = sp.Symbol("_nu", real=True)
            osc = (a, e, i, raan, argp, angle)
            mean = mean_anomaly(e, angle)
        at = {angle: g.from_sympy(true, symbols={ecc: E})}       # the true angle at the node
        pos, vel, basis = _orbit(self.coordinates, osc, mu)
        steps = {name: g.from_sympy(x, symbols=at) for name, x in zip(STATES, [*pos, *vel])}
        steps["t"] = g.from_sympy(t + s / n)
        accel = g.substitute(accel, steps)
        D = []
        for b in basis:
            d = g.zero
            for c, x in zip(b, accel):
                d = g.add(d, g.mul(g.from_sympy(c, symbols=at), x))
            D.append(d)
        Ds = sp.symbols("_D_r _D_t _D_n", real=True)
        gauss = gauss_equinoctial if self.coordinates == "equinoctial" else gauss_keplerian
        rates = gauss(osc, mu, Ds)
        # the perturbation alone: the true angle's two-body rate taken out, and the mean
        # angle's from the true one's and the elements' it depends on
        rates[5] = rates[5] - rates[5].subs(dict.fromkeys(Ds, 0))
        mean_rate = sum(sp.diff(mean, x) * r for x, r in zip(osc, rates) if mean.has(x))
        bodies = [g.from_sympy(r, symbols={**at, **dict(zip(Ds, D))}) for r in [*rates[:5], mean_rate]]
        xs, ws = hvc.gauss_legendre(nodes, -math.pi, math.pi)
        ws = [w / (2 * math.pi) for w in ws]
        out = [g.quadrature(b, _AVERAGE, xs, ws) for b in bodies]
        out[5] = g.add(g.from_sympy(n), out[5])
        return out

    def from_cartesian(self, r, v):
        """The state in the propagator's coordinates from position and velocity. For
        averaged propagation these are the osculating elements in the mean elements' set
        (the mean angle for the true one): the short-periodic terms are not removed."""
        if self.coordinates == "cartesian":
            return np.concatenate([r, v]).astype(float)
        convert = cartesian_to_equinoctial if self.coordinates == "equinoctial" else cartesian_to_keplerian
        x = convert(r, v, self.mu)
        return mean_from_true(self.coordinates, x) if self.averaged else x

    def to_cartesian(self, x):
        """``(r, v)`` from the state in the propagator's coordinates (for averaged
        propagation, as osculating elements: the short-periodic terms are not added)."""
        x = np.asarray(x, dtype=float)
        if self.coordinates == "cartesian":
            return x[:3], x[3:]
        if self.averaged:
            x = true_from_mean(self.coordinates, x)
        convert = equinoctial_to_cartesian if self.coordinates == "equinoctial" else keplerian_to_cartesian
        return convert(x, self.mu)

    @cached_property
    def _cartesian_jacobian(self):
        """``d(r, v)/d(state)`` as a NumPy function of the state."""
        el = sp.symbols(self.states, real=True)
        pos, vel, _ = _orbit(self.coordinates, el, self.mu)
        J = sp.Matrix([*pos, *vel]).jacobian(sp.Matrix(el))
        fn = sp.lambdify(el, J, modules="numpy", cse=True)
        return lambda x: np.asarray(fn(*x), dtype=float)

    @property
    def epoch(self):
        return self.model.epoch

    @property
    def kernels(self):
        """The compiled kernels (compiled on first use)."""
        if self._kernels is None:
            self._kernels = self.system.compile()
        return self._kernels

    def segment(self, t):
        """The segment ``[t_a, t_b]`` (seconds since the epoch) holding ``t``: the UTC
        day, cut at the model's breakpoints and partitions, or everything when no
        force uses segment data."""
        if not self.model.params:
            return -math.inf, math.inf
        e = self.epoch + t
        day = math.floor(e.mjd_utc())
        a = Epoch.from_utc(*_civil_from_days(day)) - self.epoch
        b = Epoch.from_utc(*_civil_from_days(day + 1)) - self.epoch
        for bp in self.model.breakpoints:
            if a < bp <= t:
                a = bp
            elif t < bp < b:
                b = bp
        for cell in self.model.partitions:
            ca, cb = cell(t)
            if cb <= t:                       # t rounded onto the cell's end
                ca, cb = cell(t + 1e-6)
            a, b = max(a, ca), min(b, cb)
        return a, b

    def _params(self, t):
        if not self.model.params:
            return None
        return self.model.values(*self.segment(t))

    def rates(self, t, x):
        """The state's rates at time ``t``, in the propagator's coordinates."""
        return self.kernels.rhs(float(t), np.asarray(x, dtype=float), self._params(t))

    def rates_jacobian(self, t, x):
        """``d(rates)/d(state)``, 6 x 6, exact, in the propagator's coordinates."""
        return self.kernels.jacobian(float(t), np.asarray(x, dtype=float), self._params(t))

    def _cartesian(self):
        if self.coordinates != "cartesian":
            raise ValueError("this propagator is in orbital elements: use rates()")

    def acceleration(self, t, r, v=(0.0, 0.0, 0.0)):
        """The total acceleration (km/s^2) at time ``t``, position ``r`` and velocity ``v``
        (Cartesian coordinates)."""
        self._cartesian()
        return self.rates(t, np.concatenate([r, v]))[3:]

    def jacobian(self, t, r, v):
        """``d(v, a)/d(r, v)``, 6 x 6, exact (Cartesian coordinates)."""
        self._cartesian()
        return self.rates_jacobian(t, np.concatenate([r, v]))

    def propagate(self, t0, r0, v0, t1, *, stm=False, events=False, rtol=1e-12, atol=1e-12, **options):
        """Integrate from ``(t0, r0, v0)`` to ``t1`` (forwards or backwards), in the
        propagator's coordinates. Returns ``(r, v)``, or with ``stm`` ``(r, v, Phi)``,
        ``Phi = d(r, v)(t1) / d(r, v)(t0)``; with ``events`` also the times of the
        model's events (such as a density table's kinks) on the way, in order."""
        if self.averaged:
            raise ValueError("averaged propagation is in mean elements: use integrate()")
        x0 = self.from_cartesian(r0, v0)
        x, phi, times = self._integrate(t0, x0, t1, stm, rtol, atol, options)
        r, v = self.to_cartesian(x)
        result = (r, v)
        if stm:
            if self.coordinates != "cartesian":
                phi = self._cartesian_jacobian(x) @ phi @ np.linalg.inv(self._cartesian_jacobian(x0))
            result = (r, v, phi)
        return (*result, times) if events else result

    def integrate(self, t0, x0, t1, *, stm=False, events=False, rtol=1e-12, atol=1e-12, **options):
        """Integrate the state ``x0`` (in the propagator's coordinates) from ``t0`` to
        ``t1``. Returns ``x``, or with ``stm`` ``(x, Phi)``, ``Phi = dx(t1)/dx(t0)``;
        with ``events`` also the times of the model's events on the way."""
        x, phi, times = self._integrate(t0, x0, t1, stm, rtol, atol, options)
        result = (x, phi) if stm else (x,)
        if events:
            return (*result, times)
        return result if stm else x

    def _integrate(self, t0, x0, t1, stm, rtol, atol, options):
        t0, t1 = float(t0), float(t1)
        if self.model.events:
            # the model's events mark kinks of the rates: reach each by stepping to it
            # (on a step's interpolant the state would carry the error from past it),
            # and look inside steps for a pair of crossings (an apse near a node)
            options.setdefault("step_to_event", True)
            options.setdefault("event_detection", "interior")
            options.setdefault("n_interior", 4)
        x = np.asarray(x0, dtype=float).copy()
        phi = np.eye(6)
        times = []
        t = t0
        sign = 1.0 if t1 >= t0 else -1.0
        while True:
            a, b = self.segment(t if sign > 0 else t - 1e-9)
            end = min(t1, b) if sign > 0 else max(t1, a)
            p = None if not self.model.params else self.model.values(a, b)
            out = self.kernels.propagate(t, x, end, p, stm=stm, rtol=rtol, atol=atol, **options)
            if out["status"] < 0:
                raise RuntimeError(f"propagation failed (status {out['status']})")
            x = out["x"]
            times += [float(te) for te in out["event_t"]]
            if stm:
                phi = out["Phi"] @ phi
            t = end
            if t == t1:
                break
        return x, phi, times

