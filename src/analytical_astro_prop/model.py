"""What force models record themselves on: the graph, the state, the epoch and segment data.

Quantities that only NumPy can give (an ephemeris, Earth orientation, space weather) enter the
compiled equations as parameters: each segment of a propagation has its own coefficients.
"""

from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, Protocol, TypeAlias

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt

from analytical_astro_prop.timescales import Epoch
from analytical_astro_prop.types import FloatArray, Scalar

if TYPE_CHECKING:
    from analytical_astro_prop.eop import EOPTable

#: ``provide(t_a, t_b)``: a segment's data, from its start and end (s from the epoch).
Provider: TypeAlias = Callable[[float, float], npt.ArrayLike]
#: ``cell(t)``: the ``(start, end)`` of the cell holding ``t`` (s from the epoch).
Partition: TypeAlias = Callable[[float], tuple[float, float]]
#: Nested lists of graph nodes: a rotation matrix and its time derivative.
NodeMatrices: TypeAlias = tuple[list[list[hvc.Node]], list[list[hvc.Node]]]

STATES = ("x", "y", "z", "vx", "vy", "vz")


class Force(Protocol):
    """A force model: its acceleration (three steps) recorded on a :class:`Model`."""

    def on_graph(self, model: "Model") -> Sequence[int]:
        """Record the acceleration at the model's time, position and velocity.

        Parameters
        ----------
        model : Model
            The propagator's model, to record on.

        Returns
        -------
        Sequence[int]
            The acceleration's three components, as steps.
        """
        ...


def chebyshev(graph: hvc.Graph, coeffs: Sequence[int], u: int) -> int:
    """``sum_k c_k T_k(u)`` recorded by Clenshaw's recurrence.

    Parameters
    ----------
    graph : hvc.Graph
        The graph to record on.
    coeffs : Sequence[int]
        The coefficients ``c_k``, as steps.
    u : int
        The argument, as a step.

    Returns
    -------
    int
        The sum's step.
    """
    g = graph
    b1 = b2 = g.zero
    two_u = g.mul(g.const(2.0), u)
    for c in reversed(coeffs[1:]):
        b1, b2 = g.add(g.sub(g.mul(two_u, b1), b2), c), b1
    return g.add(g.sub(g.mul(u, b1), b2), coeffs[0])


def chebyshev_fit(fn: Callable[[FloatArray], npt.ArrayLike], a: float, b: float, degree: int) -> FloatArray:
    """Chebyshev coefficients of a function's interpolant at the Chebyshev nodes of an interval.

    The series is in ``u = (2t - a - b) / (b - a)``.

    Parameters
    ----------
    fn : Callable[[FloatArray], npt.ArrayLike]
        The function, vectorized in ``t``.
    a : float
        The interval's start.
    b : float
        The interval's end.
    degree : int
        Degree of the interpolant.

    Returns
    -------
    FloatArray
        The coefficients, one row per quantity ``fn`` returns.
    """
    n = degree + 1
    k = np.arange(n)
    u = np.cos(np.pi * (k + 0.5) / n)
    t = (a + b) / 2 + (b - a) / 2 * u
    y = np.atleast_2d(fn(t))                    # (quantities, nodes)
    basis = np.cos(np.outer(np.arange(n), np.pi * (k + 0.5) / n))    # T_j(u_k)
    c = 2.0 / n * y @ basis.T
    c[:, 0] /= 2
    return c


class Model:
    """What a force model records itself with: ``graph``, the steps ``t``, ``r`` and
    ``v``, the ``epoch`` (an :class:`~analytical_astro_prop.timescales.Epoch`, or None)
    and :meth:`segment_data`. ``shared`` caches steps that several forces use (the
    Earth's orientation, say), by key."""

    def __init__(self, epoch: Epoch | None = None, split_central: bool = False) -> None:
        g = self.graph = hvc.Graph()
        self.epoch = epoch
        self.split_central = split_central
        self.central_mu: Scalar | None = None
        self.t = g.input("t")
        x = [g.input(s) for s in STATES]
        self.r, self.v = x[:3], x[3:]
        self.params: list[str] = []
        self.providers: list[tuple[int, int, Provider]] = []
        #: Steps several forces use, by key: vectors (``steps``), scalars (``step``), the
        #: Earth-fixed rotation and its rate as nodes, and the Earth orientation (its
        #: table and rotation) by degree.
        self.steps: dict[Hashable, list[int]] = {}
        self.step: dict[Hashable, int] = {}
        self.earth_fixed: NodeMatrices | None = None
        self.orientation: dict[int, tuple[EOPTable, list[list[int]]]] = {}
        self.breakpoints: set[float] = set()
        self.partitions: list[Partition] = []
        self.events: list[hvc.Event] = []
        self._u: int | None = None

    def require_epoch(self, what: str) -> Epoch:
        """The epoch, for a force that depends on the date.

        Parameters
        ----------
        what : str
            What needs it, for the error message.

        Returns
        -------
        Epoch
            The epoch.

        Raises
        ------
        ValueError
            If the propagator has none.
        """
        if self.epoch is None:
            raise ValueError(f"{what} needs the propagator's epoch")
        return self.epoch

    def central(self, mu: Scalar) -> bool:
        """Whether the propagator integrates the central body's point mass itself.

        A force whose acceleration includes that point mass calls this, and records only the rest
        when the answer is true (in orbital elements).

        Parameters
        ----------
        mu : Scalar
            The point mass's gravitational parameter.

        Returns
        -------
        bool
            True if the force is to leave the point mass out.

        Raises
        ------
        ValueError
            If another force already gave a different point mass.
        """
        if not self.split_central:
            return False
        if self.central_mu is not None and float(self.central_mu) != float(mu):
            raise ValueError(f"two central point masses: {self.central_mu} and {mu}")
        self.central_mu = mu
        return True

    def add_event(self, guard: int) -> None:
        """Restart the integration where a guard crosses zero.

        For a force that is continuous but not smooth (a kink in a density table, say), so that
        the integrator keeps its order. The state transition matrix passes unchanged.

        Parameters
        ----------
        guard : int
            The guard, as a step.
        """
        self.events.append(hvc.Event(guard=int(guard), name=f"kink{len(self.events)}"))

    def add_breakpoint(self, t: float) -> None:
        """End a segment at an instant where some segment data jumps.

        Parameters
        ----------
        t : float
            The instant, s from the epoch.
        """
        self.breakpoints.add(float(t))

    def add_partition(self, cell: Partition) -> None:
        """End segments where the cells of a partition of time do, such as an ephemeris's chunks.

        Parameters
        ----------
        cell : Partition
            Returns the cell ``(t_a, t_b)`` with ``t_a <= t < t_b``, in s from the epoch.
        """
        self.partitions.append(cell)

    def segment_data(self, name: str, n: int, provide: Provider) -> list[int]:
        """Parameters that get new values in each segment.

        Parameters
        ----------
        name : str
            Prefix of the parameters' names.
        n : int
            Number of parameters.
        provide : Provider
            Their values over a segment, from its start and end.

        Returns
        -------
        list[int]
            The parameters' steps.

        Raises
        ------
        ValueError
            If the propagator has no epoch.
        """
        if self.epoch is None:
            raise ValueError(f"{name}: a force that depends on the date needs the propagator's epoch")
        names = [f"{name}{k}" for k in range(n)]
        ids = [self.graph.input(m) for m in names]
        self.params += names
        self.providers.append((len(self.params) - n, n, provide))
        return ids

    def segment_time(self) -> int:
        """The time across the current segment, scaled to [-1, 1] for Chebyshev series.

        Returns
        -------
        int
            Its step.
        """
        if self._u is None:
            ta, scale = self.segment_data("_segment", 2, lambda a, b: [a, 2.0 / (b - a)])
            g = self.graph
            self._u = g.sub(g.mul(g.sub(self.t, ta), scale), g.one)
        return self._u

    def series(self, name: str, fn: Callable[[FloatArray], npt.ArrayLike], degree: int) -> list[int]:
        """A Chebyshev series fitted to a function of time over each segment.

        Parameters
        ----------
        name : str
            Prefix of the coefficients' names.
        fn : Callable[[FloatArray], npt.ArrayLike]
            The function, vectorized in seconds from the epoch, returning one row per quantity.
        degree : int
            Degree of the series. The fit is exact for polynomials up to it.

        Returns
        -------
        list[int]
            One step per quantity.
        """
        u = self.segment_time()
        probe = np.atleast_2d(fn(np.zeros(1)))
        q = probe.shape[0]
        n = degree + 1
        coeffs = self.segment_data(name, q * n,
                                   lambda a, b: chebyshev_fit(fn, a, b, degree).ravel())
        return [chebyshev(self.graph, coeffs[i * n:(i + 1) * n], u) for i in range(q)]

    def values(self, t_a: float, t_b: float) -> FloatArray:
        """The parameters' values over a segment.

        Parameters
        ----------
        t_a : float
            The segment's start, s from the epoch.
        t_b : float
            The segment's end, s from the epoch.

        Returns
        -------
        FloatArray
            One value per parameter.
        """
        p = np.zeros(len(self.params))
        for start, n, provide in self.providers:
            p[start:start + n] = provide(t_a, t_b)
        return p
