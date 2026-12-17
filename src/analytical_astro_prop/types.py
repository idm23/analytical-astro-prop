"""Type aliases shared by the modules, and helpers for code on numbers or graph nodes."""

from collections.abc import Sequence
from typing import TypeAlias

import hybrid_variational_compiler as hvc
import numpy as np
import numpy.typing as npt
import sympy as sp

#: A NumPy array of floats.
FloatArray: TypeAlias = npt.NDArray[np.float64]
#: A number, or a node of a ``hybrid_variational_compiler`` graph (code written once for
#: both: evaluated directly, or recorded onto the graph).
Value: TypeAlias = hvc.Node | float
#: A SymPy expression or a number (the symbolic modules take either).
Scalar: TypeAlias = sp.Expr | float
#: A 3-vector for the symbolic modules: a SymPy column Matrix or a sequence of scalars.
VectorLike: TypeAlias = sp.Matrix | Sequence[Scalar]


def number(v: Value) -> float:
    """A value known to be a number here: code that runs on numbers or graph nodes takes
    all its inputs one way or the other.

    Parameters
    ----------
    v : Value
        The value.

    Returns
    -------
    float
        The number.

    Raises
    ------
    TypeError
        If ``v`` is a graph node.
    """
    if isinstance(v, hvc.Node):
        raise TypeError("expected a number, not a graph node")
    return v


def step(g: hvc.Graph, v: Value) -> int:
    """A value as a step of ``g`` (a number as a constant).

    Parameters
    ----------
    g : hvc.Graph
        The graph to record on.
    v : Value
        The value.

    Returns
    -------
    int
        The step's id.
    """
    return v.id if isinstance(v, hvc.Node) else g.const(float(v))
