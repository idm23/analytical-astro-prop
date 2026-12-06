"""Symbolic orbital dynamics: force models and equations of motion in SymPy.

Everything is a SymPy expression, so it can be differentiated exactly (an indirect
method needs the dynamics' Jacobian for its costate equations, a shooting method the
variational equations) and compiled. Numbers come from the same expressions through
:func:`numeric`, so the model that is optimized and the model that checks the answer
are one.

The package never imports ``auto_optimal_control``: it is a base that optimal control
problems are built on (``auto_optimal_control.orbits`` builds its low-thrust transfers
on :func:`equinoctial`), and its expressions go into ``derive`` as they are.

- :mod:`~analytical_astro_prop.constants`: bodies (Earth: EGM2008 zonal harmonics)
  and canonical units.
- :mod:`~analytical_astro_prop.elements`: Keplerian, Cartesian and modified
  equinoctial elements, symbolic and numeric.
- :mod:`~analytical_astro_prop.forces`: accelerations (point mass, zonal harmonics)
  as SymPy vectors, and their projection on the radial / transverse / normal frame.
- :mod:`~analytical_astro_prop.dynamics`: equations of motion, Cartesian and modified
  equinoctial (Gauss's variational equations), with any extra acceleration (a
  thrust) added.
"""

from analytical_astro_prop.constants import EARTH, Body, CanonicalUnits
from analytical_astro_prop.dynamics import cartesian, equinoctial
from analytical_astro_prop.elements import (
                                            cartesian_to_equinoctial,
                                            equinoctial_to_cartesian,
                                            equinoctial_to_keplerian,
                                            keplerian_to_equinoctial,
                                            symbolic_equinoctial_to_cartesian,
)
from analytical_astro_prop.forces import Gravity, numeric, rtn_basis

__all__ = [
                                            "EARTH",
                                            "Body",
                                            "CanonicalUnits",
                                            "Gravity",
                                            "cartesian",
                                            "cartesian_to_equinoctial",
                                            "equinoctial",
                                            "equinoctial_to_cartesian",
                                            "equinoctial_to_keplerian",
                                            "keplerian_to_equinoctial",
                                            "numeric",
                                            "rtn_basis",
                                            "symbolic_equinoctial_to_cartesian",
]
