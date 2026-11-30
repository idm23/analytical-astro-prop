# analytical-astro-prop

Satellite orbit propagation with the equations of motion generated
symbolically in SymPy. Every force model is a SymPy expression, so its
Jacobian is exact (an indirect method needs it for the costate equations, a
shooting method for the variational equations) and it compiles to fast
numerical code. The model that is optimized and the model that checks the
answer are the same expressions.

It is the dynamics layer for orbit problems in
[auto-optimal-control](https://github.com/idm23/auto-optimal-control) (AOC):
AOC's low-thrust transfers are written on this package's modified
equinoctial equations. This package never imports AOC, so it can be used on
its own.

> **Status: pre-alpha.** Two-body and zonal gravity (EGM2008, J2 to J6),
> Cartesian and modified equinoctial equations of motion with an optional
> thrust, and element conversions are in place.

## What's in it

- `analytical_astro_prop.constants`: bodies (`EARTH`, with EGM2008 zonal
  harmonics) and `CanonicalUnits` (`mu = 1`, lengths in a chosen unit).
- `analytical_astro_prop.elements`: Keplerian, Cartesian and modified
  equinoctial elements, as NumPy conversions and as SymPy expressions.
- `analytical_astro_prop.forces`: accelerations as SymPy vectors. Point mass
  and zonal harmonics, the zonals as the exact gradient of their potential,
  and `rtn_basis` for the radial / transverse / normal frame.
- `analytical_astro_prop.dynamics`: `cartesian` (Newton) and `equinoctial`
  (Gauss's variational equations) equations of motion, with any extra
  acceleration, such as a thrust, added.

## Installation

```bash
git clone https://github.com/idm23/analytical-astro-prop
cd analytical-astro-prop
uv sync
uv run pytest
```

The package is not on PyPI yet.

## Example: an orbit under J2, propagated in equinoctial elements

```python
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from analytical_astro_prop import (EARTH, CanonicalUnits, Gravity, equinoctial,
                                   equinoctial_to_keplerian, keplerian_to_equinoctial,
                                   numeric)

units = CanonicalUnits.of(EARTH)                    # mu = 1, lengths in Earth radii
gravity = Gravity.of(EARTH, degree=2, units=units)  # point mass + J2

mee = sp.symbols("p f g h k L", real=True)
rates = equinoctial(gravity, mee)                   # six SymPy expressions
rhs = numeric(rates, mee)                           # compiled to NumPy

# The ISS's orbit: 420 km, 51.6 deg, for one day.
x0 = keplerian_to_equinoctial(1 + 420 / EARTH.radius, 0.001, np.radians(51.6), 0.3, 0.0, 0.0)
sol = solve_ivp(lambda t, x: rhs(*x), (0, 86400 / units.time), x0, rtol=1e-10, atol=1e-12)
a, e, i, raan, argp, nu = equinoctial_to_keplerian(sol.y[:, -1])
print(f"the node moved {np.degrees(raan - 0.3):.2f} deg in a day")   # about -5 deg
```

Because `rates` are SymPy expressions, `sp.Matrix(rates).jacobian(mee)` is
the exact Jacobian, and a thrust is one more argument:
`equinoctial(gravity, mee, thrust=[0, T, 0])` pushes along the transverse
direction.
