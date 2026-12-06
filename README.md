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
> thrust, element conversions, a compiled propagator with its exact state
> transition matrix, time scales and the GCRF / ITRF frames (IERS 2010), and
> full gravity fields (EIGEN-6S and the ICGEM, SHM, EGM, SHA and GRGS formats,
> time-variable terms included), and the Sun, Moon and planets from the JPL
> DE440 ephemeris as third bodies, drag (exponential, Harris-Priester and
> NRLMSISE-00 with CSSI space weather), solar radiation pressure with the
> Earth's and the Moon's shadows, and the relativistic corrections
> (Schwarzschild, Lense-Thirring, de Sitter) are in place, checked against
> Orekit.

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
- `analytical_astro_prop.timescales`: `Epoch`, and TAI, UTC (leap seconds),
  TT, TDB and UT1.
- `analytical_astro_prop.eop`: Earth orientation parameters (IERS
  `finals2000A`), interpolated as Orekit does.
- `analytical_astro_prop.frames`: GCRF, EME2000 and ITRF by the IERS 2010
  CIO-based transformation (IAU 2006/2000A precession-nutation), as matrices
  and as steps of a propagator's graph.
- `analytical_astro_prop.gravity`: spherical-harmonics gravity fields. Readers
  for the ICGEM (1.0 and 2.0), SHM, EGM, SHA and GRGS formats, compressed or
  not, with their trends, periodic terms and pieces; the potential's exact
  gradient and Hessian by the normalized Cunningham recursion; and
  `GravityField`, the force model, compiled to C behind the propagator's graph
  so that the state transition matrix uses the exact Hessian.
- `analytical_astro_prop.ephemerides`: the JPL DE binary ephemerides (DE440
  by default) and `ThirdBody`, the attraction of the Sun, the Moon or a planet.
  In a propagator the bodies' positions are the ephemeris's own polynomials
  in TDB, so they and their time derivatives are exact.
- `analytical_astro_prop.atmosphere`: `Drag`, with the air co-rotating at the
  exact rate of the GCRF-ITRF rotation, an isotropic spacecraft
  (`IsotropicDrag`), and the `SimpleExponential` and `HarrisPriester`
  densities, on WGS84 geodetic heights. Harris-Priester's table has kinks
  (the rates are continuous but not smooth at its heights): the propagator
  restarts at each one, reached by stepping to it, so a propagation converges
  as a smooth one does.
- `analytical_astro_prop.nrlmsise00`: the NRLMSISE-00 atmosphere, ported from
  Orekit (13.1.9) and written once for numbers and graph nodes, and
  `NRLMSISE00`, its density for `Drag`. The space weather, the day of the year
  and the UT1 time of day are exact segment data (segments also end every
  three hours UTC and at 0h UT1); the propagator restarts where the orbit
  crosses one of the heights where the model switches branch.
- `analytical_astro_prop.spaceweather`: the CSSI space weather file (F10.7
  and Ap), read as Orekit's `CssiSpaceWeatherData` reads it.
- `analytical_astro_prop.radiation`: `SolarRadiationPressure` on an isotropic
  spacecraft (`IsotropicRadiation`), as Orekit has it: the flux falls as the
  inverse square of the distance to the Sun, and the lighting ratio is the part
  of the Sun's disk in view past the Earth's limb (on the WGS84 ellipsoid) and
  any other occulting body (`occulting=("moon",)`), with Orekit's correction
  where two of them cover it. The penumbra's overlap of disks is evaluated
  without the cancellation of Orekit's formula. The propagator restarts at each
  edge of each umbra and penumbra, where the ratio has a kink.
- `analytical_astro_prop.relativity`: the three relativistic terms of the
  IERS Conventions (2010): `Schwarzschild`, `LenseThirring` (about the ITRF
  pole) and `DeSitter` (from the ephemeris's Sun), as Orekit has them, but
  for one thing: Orekit's de Sitter term mixes the Sun's equatorial frame with
  the GCRF and so precesses about the wrong axis; ours uses the GCRF
  (`orekit_frame=True` reproduces Orekit's).
- `analytical_astro_prop.data`: the data files (leap seconds, Earth
  orientation, ephemerides, gravity fields, space weather), fetched at a
  pinned commit.
- `analytical_astro_prop.propagation`: `Propagator`, the Cartesian equations
  of motion under a list of force models, compiled to C with their exact
  Jacobian and state transition matrix by
  [hybrid-variational-compiler](https://github.com/idm23/hybrid-variational-compiler)
  and integrated by
  [fast-numerical-integration](https://github.com/idm23/fast-numerical-integration);
  in Cartesian coordinates or in orbital elements (modified equinoctial or
  Keplerian, by Gauss's variational equations) under the same forces; and
  averaged, in mean elements, each rate the mean over one revolution of Gauss's
  equations with every force where and when the orbit passes (a first-order
  average, as in DSST), by Gauss-Legendre quadrature in the compiled C.
- `analytical_astro_prop.orekit`: Orekit as the reference the force models are
  checked against (the `orekit` extra).

## Installation

```bash
pip install analytical-astro-prop
python -m analytical_astro_prop.data fetch    # about 40 MB
```

Compiling a propagator needs a C compiler. For development:

```bash
git clone https://github.com/idm23/analytical-astro-prop
cd analytical-astro-prop
uv sync
uv run python -m analytical_astro_prop.data fetch
uv run pytest
```

CI also runs `uv run ruff check .` and `uv run pyright` (with `uv sync --extra orekit`,
so pyright reads Orekit's stubs). Every function is annotated, without `Any`, and
neither checker is silenced by suppression comments. The package ships `py.typed`.

The data is the [orekit-data](https://gitlab.orekit.org/orekit/orekit-data)
repository (IERS, JPL, ICGEM and CSSI files in one layout) at a pinned
commit, in the user cache or `$ANALYTICAL_ASTRO_PROP_DATA`. Orekit reads the
same files, so the comparisons below test the models, not the data. Time
dependent quantities enter a compiled propagator as polynomials over segments
of the propagation: the Earth's orientation over each UTC day, and the JPL
ephemeris's own polynomials over its chunks (the segments end where they do),
so their time derivatives are exact too.

## Checking against Orekit

The force models are compared with [Orekit](https://www.orekit.org)'s, force
by force (accelerations to round-off) and over propagations (positions and the
state transition matrix). Orekit runs through `orekit-jpype`, with a JDK from
a wheel, and its data is fetched at a pinned commit:

```bash
uv sync --extra orekit
uv run python -m analytical_astro_prop.data fetch
uv run pytest tests/orekit
```

Without the extra or the data, those tests are skipped. CI runs them in a
separate job.

| comparison | agreement |
|---|---|
| time scales (TAI, UTC, TT, TDB, UT1), 1990 to 2026 | 1e-10 s |
| Earth orientation parameters (pole, dX, dY) | round-off |
| GCRF to ITRF (IERS 2010, simple EOP) | 4e-12 rad, Orekit's own ERA resolution; precession-nutation 6e-14 rad |
| two days under zonals about the ITRF pole, across two UTC midnights | position within 2 mm |
| zonal acceleration (J2 to J6), 50 points from 150 km to 45,000 km | 1e-12 relative |
| one day under J2 to J6: ISS, sun-synchronous, GTO, Molniya and GEO orbits | position within 1 mm, STM within 1e-8 of its largest entry |
| gravity field files in every format (and `.gz`, `.Z`), read by both | coefficients to round-off, time terms included |
| EIGEN-6S to degree 60 on dates from 1997 to 2026 (trends and annual, semi-annual terms) | round-off |
| EIGEN-6S 40 x 40 acceleration, 40 points from 150 km to 45,000 km | 2e-13 of the perturbation |
| six hours of LEO in EIGEN-6S 8 x 8 and 30 x 30 across a UTC midnight | position within 1 um, STM within 1e-10 |
| Sun, Moon, planets and Earth-Moon barycentre from DE440, 100 dates from 1990 to 2149 | round-off (0.2 um for the Moon); GMs to the last bit |
| third-body acceleration (Sun, Moon, Venus, Jupiter), 80 points | round-off |
| five days of GEO under the Sun and Moon | position within 0.01 mm, STM within 1e-12 |
| six hours of LEO in EIGEN-6S 12 x 12 with the Sun and Moon | position within 1 um, STM within 1e-12 |
| geodetic coordinates on WGS84, 300 points to 45,000 km | round-off |
| exponential and Harris-Priester densities, 40 points over 60 days | 1e-13 |
| drag acceleration | round-off with Orekit's air velocity; 3e-10 with ours (the exact rotation rate, not Orekit's `Omega (1 - LOD/86400)`) |
| a day of LEO at 350 km in EIGEN-6S 8 x 8, exponential drag | position within 50 um, STM within 1e-10 |
| the same with Harris-Priester, Orekit stopped at our kinks | position within 50 um, STM within 2e-6 (Orekit's STM is not error-controlled across the restarts) |
| NRLMSISE-00 itself (Orekit's `Output`), random inputs over all its branches, both Ap modes | 2e-14 |
| CSSI space weather (F10.7, its average, the seven Ap), observed and predicted | exact |
| NRLMSISE-00 density at positions, apparent and mean local solar time | 2e-12 (the round-off of the inputs) |
| a day from 290 to 480 km through the May 2024 storm in EIGEN-6S 8 x 8 with NRLMSISE-00, Orekit stopped at our restarts | position within 0.5 um, STM within 2e-10 |
| shadow angles (separation, the WGS84 limb, the Sun's radius), at the solar eclipse of April 2024 and the lunar eclipse of September 2024 | round-off |
| lighting ratio with the Earth and the Moon (mutual eclipses included) | 1e-11 from Orekit's formula in 50 digits; 1e-9 from Orekit's doubles, whose penumbra formula cancels |
| a day of LEO at 700 km through 15 eclipses in EIGEN-6S 8 x 8 with radiation pressure, Orekit stopped at our restarts | position within 0.06 mm; STM within 1.5e-7 of central differences (Orekit's drifts from it by 1.4e-5 after its eclipse events) |
| three hours at the GEO radius through the Moon's shadow at the April 2024 eclipse, with the Sun and Moon | position within 5 um, STM within 2e-10 |
| a day of mean elements in LEO against DSST: zonal J2-J6; J2 with the Sun and Moon; J2 with exponential drag | p within 1 um; 0.5 mm; 2 mm (of a 250 m decay) |
| Schwarzschild, Lense-Thirring and de Sitter accelerations, 200 states from 1990 to 2027 | round-off; 1e-11 (the ITRF pole); 1e-9 with Orekit's frames (the Sun's velocity per second of TDB) |
| a day of LEO at 700 km and five of GEO under the three terms (effects of 2.5 m and 0.6 m) | position within 6 um, STM within 4e-12 |

## Example: a compiled propagator with its state transition matrix

```python
from analytical_astro_prop import EARTH, Gravity
from analytical_astro_prop.propagation import Propagator

prop = Propagator([Gravity.of(EARTH, degree=6)])       # compiled on first use, then cached
r, v, Phi = prop.propagate(0.0, [7000.0, 0, 0], [0, 7.5, 1.0], 86400.0, stm=True)
```

## Example: an orbit in the full EIGEN-6S field, with the Sun, the Moon, drag, radiation pressure and relativity

```python
from analytical_astro_prop import gravity
from analytical_astro_prop.propagation import Propagator
from analytical_astro_prop.timescales import Epoch

from analytical_astro_prop.atmosphere import Drag, IsotropicDrag
from analytical_astro_prop.ephemerides import ThirdBody
from analytical_astro_prop.nrlmsise00 import NRLMSISE00
from analytical_astro_prop.radiation import IsotropicRadiation, SolarRadiationPressure
from analytical_astro_prop.relativity import DeSitter, LenseThirring, Schwarzschild

field = gravity.eigen6s(40)                        # or gravity.read("my_field.gfc.gz")
prop = Propagator([gravity.GravityField(field),    # central term, harmonics, the Earth's rotation
                   ThirdBody("sun"), ThirdBody("moon"),
                   Drag(NRLMSISE00(), IsotropicDrag(area=10.0, cd=2.2, mass=1000.0)),   # m^2, kg
                   SolarRadiationPressure(IsotropicRadiation(area=10.0, cr=1.5, mass=1000.0),
                                          occulting=("moon",)),
                   Schwarzschild(field.mu), LenseThirring(field.mu), DeSitter()],
                  epoch=Epoch.from_utc(2026, 12, 1))
r, v, Phi = prop.propagate(0.0, [6778.0, 0, 0], [0, 4.7, 6.0], 86400.0, stm=True)
```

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
