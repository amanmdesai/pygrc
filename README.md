# pygrc

[![License](https://img.shields.io/github/license/amanmdesai/pygrc)](https://github.com/amanmdesai/pygrc/blob/master/LICENSE.txt)
[![CI Tests](https://github.com/amanmdesai/pygrc/actions/workflows/test.yaml/badge.svg)](https://github.com/amanmdesai/pygrc/actions/workflows/test.yaml)
[![Publish](https://github.com/amanmdesai/pygrc/actions/workflows/publish.yml/badge.svg)](https://github.com/amanmdesai/pygrc/actions/workflows/publish.yml)
[![PyPI Version](https://img.shields.io/pypi/v/pygrc)](https://pypi.org/project/pygrc/)
[![Python Versions](https://img.shields.io/pypi/pyversions/pygrc)](https://pypi.org/project/pygrc/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.7546312.svg)](https://doi.org/10.5281/zenodo.7546312)
[![Journal of Brief Ideas](https://img.shields.io/badge/Journal_of_Brief_Ideas-10.5281/zenodo.8092602-red)](https://beta.briefideas.org/ideas/71d1533579769a11cae153150ce6f3ea)

## Author

Aman Desai

##  Description

A package to read and fit SPARC data for Galactic Rotation Curves, meant to simplify testing models against data and to make rotation curve analysis accessible to undergraduates.

Galaxy rotation curves show the orbital velocity of stars and gas against their radial distance from the galactic center. pygrc reads the data with pandas, fits with [iminuit](https://scikit-hep.org/iminuit/) (least squares) and plots with matplotlib. A model is any Python function `f(r, *parameters)`.

## Installation

Requires Python 3.11 or newer.

```bash
python -m pip install pygrc
```

or, in a [uv](https://docs.astral.sh/uv/) project:

```bash
uv add pygrc
```

From source, with the notebook and test tools (pip 25.1 or newer):

```bash
git clone https://github.com/amanmdesai/pygrc.git
cd pygrc
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebooks]" --group dev
pytest
```

## Data

Download `Rotmod_LTG.zip` from the [SPARC database](https://astroweb.cwru.edu/SPARC/) and unzip it.

## Built-in models

```python
import pygrc as gr

df = gr.Reader.read("NGC5055_rotmod.dat")
m, model = gr.fit_galaxy(df, "nfw")
print(m.valid, m.fval / m.ndof)
```

The baryonic contribution is V_bar^2 = Vgas |Vgas| + Y_disk Vdisk |Vdisk| + Y_bulge Vbul |Vbul| ([arXiv:1606.09251](https://arxiv.org/abs/1606.09251)), where Y is the stellar mass-to-light ratio at 3.6 micron.

| Name | Model | Free parameters | Reference |
|------|-------|-----------------|-----------|
| `newtonian` | baryons only | `ml_disk`, `ml_bulge` | [arXiv:1606.09251](https://arxiv.org/abs/1606.09251) |
| `mond` | MOND, "simple" interpolation, a0 = 1.2e-10 m/s^2 | `ml_disk`, `ml_bulge` | [arXiv:astro-ph/0506723](https://arxiv.org/abs/astro-ph/0506723) |
| `rar` | radial acceleration relation | `ml_disk`, `ml_bulge` | [arXiv:1609.05917](https://arxiv.org/abs/1609.05917) |
| `nfw` | baryons + NFW halo | + `v200`, `c` | [arXiv:astro-ph/9611107](https://arxiv.org/abs/astro-ph/9611107) |
| `iso` | baryons + pseudo-isothermal halo | + `rho0`, `rc` | [Begeman et al. 1991](https://doi.org/10.1093/mnras/249.3.523), [arXiv:2001.10538](https://arxiv.org/abs/2001.10538) |
| `burkert` | baryons + Burkert halo | + `rho0`, `r0` | [arXiv:astro-ph/9504041](https://arxiv.org/abs/astro-ph/9504041) |

`mond_velocity(..., interpolation="standard")` is from [Milgrom 1983](https://doi.org/10.1086/161131), reviewed in [arXiv:1112.3960](https://arxiv.org/abs/1112.3960). Units are kpc, km/s and Msun/kpc^3; H0 = 73 km/s/Mpc.

`fit_galaxy` puts Gaussian priors of 25% width on the mass-to-light ratios (disk 0.5, bulge 0.7), close to the 0.1 dex lognormal priors of [arXiv:1803.00022](https://arxiv.org/abs/1803.00022); pass `priors=False` to remove them. `ml_bulge` is fixed for galaxies without a bulge.

Limitations: distance and inclination uncertainties are not propagated, the MOND models neglect the external field effect, and the halo fits impose no mass-concentration relation. Check whether halo parameters sit at their limits.

## Example Usage

Read a galaxy and plot its velocity components:

```python
import numpy as np
import matplotlib.pyplot as plt
import pygrc as gr

df = gr.Reader.read("NGC5055_rotmod.dat")
gr.Plot().overlap(df, "Rad", ["Vobs", "Vgas", "Vbul", "Vdisk"], y_label="Velocity (km/s)", save_name="NGC5055")
```

Define models. These follow Wojnar, Sporea & Borowiec ([arXiv:1804.09620](https://arxiv.org/abs/1804.09620)):

```python
G = 4.30091e-6  # kpc (km/s)^2 / Msun


def mass(r, M0, R0):
    return M0 * (1 - (1 + r / R0) * np.exp(-r / R0))


def modified_gravity(r, M0, r0, R0, b):
    return np.sqrt(G * mass(r, M0, R0) / r * (1 + b * (1 + r / r0)))


def newton(r, M0, R0):
    return np.sqrt(G * mass(r, M0, R0) / r)
```

Fit them. Initial values, limits and fixed flags are in the order of the function arguments:

```python
m_1 = gr.Fit(df["Rad"], df["Vobs"], 1e10, 3.0, 3.0, 0.352)
m1 = m_1.fit_lsq(modified_gravity, [(1e6, 1e13), (1, 10), (0.1, 30), (0.1, 2)], df["errV"], [False, False, True, True])

m_2 = gr.Fit(df["Rad"], df["Vobs"], 1e10, 3.0)
m2 = m_2.fit_lsq(newton, [(1e6, 1e13), (0.1, 30)], df["errV"], [False, True])

print(m1.valid, m1.fval / m1.ndof)
```

Always check `m.valid` before using a result. Then draw the profile, the contours and the fitted curves:

```python
m_2.get_profile(m2, "M0")
m_1.draw_contours(m1, ["M0", "r0"])

fig, ax = plt.subplots()
gr.Plot().plot_grc(df, m1, modified_gravity, "Modified gravity", "NGC5055", ax)
gr.Plot().plot_grc(df, m2, newton, "Newton", "NGC5055", ax)
```

See [notebooks](notebooks) for complete examples.


## References:

- Lelli, McGaugh & Schombert, SPARC ([arXiv:1606.09251](https://arxiv.org/abs/1606.09251)); data: https://astroweb.cwru.edu/SPARC/
- Wojnar, Sporea & Borowiec, Galaxies 2018, 6(3), 70 ([arXiv:1804.09620](https://arxiv.org/abs/1804.09620)); https://doi.org/10.3390/galaxies6030070
