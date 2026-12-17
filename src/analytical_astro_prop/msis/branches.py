"""Choices that work on numbers and on graph nodes.

For numbers one branch runs, as in the original code; for nodes both are recorded and the
right one selected, so the derivatives are exact.
"""

from collections.abc import Callable
from typing import TypeAlias, overload

import hybrid_variational_compiler as hvc
from hybrid_variational_compiler import Node

from analytical_astro_prop.types import Value

#: A branch's result: a value, or a tuple of them.
Branch: TypeAlias = Value | tuple[Value, ...]


@overload
def gt(x: Value, y: Value, a: Callable[[], tuple[Value, ...]],
        b: Callable[[], tuple[Value, ...]]) -> tuple[Value, ...]: ...
@overload
def gt(x: Value, y: Value, a: Callable[[], Value], b: Callable[[], Value]) -> Value: ...
def gt(x: Value, y: Value, a: Callable[[], Branch], b: Callable[[], Branch]) -> Branch:
    """``a()`` if ``x > y`` else ``b()``, with the strict comparison of the original.

    Parameters
    ----------
    x : Value
        Left-hand side.
    y : Value
        Right-hand side.
    a : Callable[[], Branch]
        What to compute where the comparison holds.
    b : Callable[[], Branch]
        What to compute elsewhere.

    Returns
    -------
    Branch
        The chosen branch's value, or a selection between both for nodes.
    """
    c = y - x
    if isinstance(c, Node):
        return select(c, b(), a())
    return a() if c < 0 else b()            # x > y, exactly, for floats


@overload
def ge(x: Value, y: Value, a: Callable[[], tuple[Value, ...]],
        b: Callable[[], tuple[Value, ...]]) -> tuple[Value, ...]: ...
@overload
def ge(x: Value, y: Value, a: Callable[[], Value], b: Callable[[], Value]) -> Value: ...
def ge(x: Value, y: Value, a: Callable[[], Branch], b: Callable[[], Branch]) -> Branch:
    """``a()`` if ``x >= y`` else ``b()`` (see :func:`gt`).

    Parameters
    ----------
    x : Value
        Left-hand side.
    y : Value
        Right-hand side.
    a : Callable[[], Branch]
        What to compute where the comparison holds.
    b : Callable[[], Branch]
        What to compute elsewhere.

    Returns
    -------
    Branch
        The chosen branch's value, or a selection between both for nodes.
    """
    c = x - y
    if isinstance(c, Node):
        return select(c, a(), b())
    return a() if c >= 0 else b()           # x >= y, exactly, for floats


def select(c: Node, a: Branch, b: Branch) -> Branch:
    """One of two recorded branches, element by element when they are tuples.

    Parameters
    ----------
    c : Node
        The condition, true where it is not negative.
    a : Branch
        The branch where the condition holds.
    b : Branch
        The branch elsewhere.

    Returns
    -------
    Branch
        The selection.

    Raises
    ------
    TypeError
        If only one of the branches is a tuple.
    """
    if isinstance(a, tuple) and isinstance(b, tuple):
        return tuple(hvc.where(c, ai, bi) for ai, bi in zip(a, b, strict=True))
    if isinstance(a, tuple) or isinstance(b, tuple):
        raise TypeError("both branches return a tuple, or neither does")
    return hvc.where(c, a, b)


def number(v: Value) -> float:
    """A value known to be a number here: the model's inputs are all numbers or all nodes.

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
    if isinstance(v, Node):
        raise TypeError("NRLMSISE-00 inputs are all numbers or all graph nodes")
    return v


def smaller(a: Value, b: Value) -> Value:
    """The smaller of two values, ``a < b ? a : b`` (``FastMath.min``).

    Parameters
    ----------
    a : Value
        First value.
    b : Value
        Second value.

    Returns
    -------
    Value
        The smaller one.
    """
    return gt(b, a, lambda: a, lambda: b)


def larger(a: Value, b: Value) -> Value:
    """The larger of two values, ``a > b ? a : b``.

    Parameters
    ----------
    a : Value
        First value.
    b : Value
        Second value.

    Returns
    -------
    Value
        The larger one.
    """
    return gt(a, b, lambda: a, lambda: b)
