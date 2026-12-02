"""Numerical propagation: the equations of motion compiled with their variational equations.

A :class:`Propagator` sums force models on one
:class:`~hybrid_variational_compiler.Graph`, as Cartesian equations of motion

    r' = v,    v' = sum of the forces' accelerations (t, r, v)

in km and s (``t`` in seconds), and compiles them with
``hybrid_variational_compiler``: the rates, their exact Jacobian, and the state
transition matrix's equations, integrated in C by ``fast_numerical_integration``.

A force model is any object with ``on_graph(graph, t, r, v)`` returning its
acceleration as three step ids, given the step ids of time, position and velocity.
:class:`~analytical_astro_prop.forces.Gravity` is one; a SymPy acceleration can be
wrapped in :class:`~analytical_astro_prop.forces.SympyForce`.
"""

import numpy as np

import hybrid_variational_compiler as hvc

STATES = ("x", "y", "z", "vx", "vy", "vz")


class Propagator:
    """Cartesian equations of motion under ``forces``, compiled once (and cached)."""

    def __init__(self, forces, name="orbit"):
        self.forces = list(forces)
        g = hvc.Graph()
        t = g.input("t")
        x = [g.input(s) for s in STATES]
        r, v = x[:3], x[3:]
        a = [g.zero] * 3
        for force in self.forces:
            fa = force.on_graph(g, t, r, v)
            a = [g.add(ai, fi) for ai, fi in zip(a, fa)]
        self.graph = g
        self.system = hvc.System(g, list(STATES), [*v, *a], name=name)
        self._kernels = None

    @property
    def kernels(self):
        """The compiled kernels (compiled on first use)."""
        if self._kernels is None:
            self._kernels = self.system.compile()
        return self._kernels

    def acceleration(self, t, r, v=(0.0, 0.0, 0.0)):
        """The total acceleration (km/s^2) at time ``t``, position ``r`` and velocity ``v``."""
        return self.kernels.rhs(float(t), np.concatenate([r, v]))[3:]

    def jacobian(self, t, r, v):
        """``d(v, a)/d(r, v)``, 6 x 6, exact."""
        return self.kernels.jacobian(float(t), np.concatenate([r, v]))

    def propagate(self, t0, r0, v0, t1, *, stm=False, rtol=1e-12, atol=1e-12, **options):
        """Integrate from ``(t0, r0, v0)`` to ``t1``. Returns ``(r, v)``, or with ``stm``
        ``(r, v, Phi)``, ``Phi = d(r, v)(t1) / d(r, v)(t0)`` (6 x 6)."""
        out = self.kernels.propagate(float(t0), np.concatenate([r0, v0]), float(t1), stm=stm,
                                     rtol=rtol, atol=atol, **options)
        if out["status"] < 0:
            raise RuntimeError(f"propagation failed (status {out['status']})")
        x = out["x"]
        if stm:
            return x[:3], x[3:], out["Phi"]
        return x[:3], x[3:]
