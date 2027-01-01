"""
Copyright (c) 2023 Aman Desai. All rights reserved.

Rotation curve models for SPARC data.

Units: radius in kpc, velocity in km/s, mass in Msun, density in Msun/kpc^3,
acceleration in m/s^2.

References:
    SPARC: Lelli, McGaugh & Schombert 2016, arXiv:1606.09251
    MOND, "simple": Famaey & Binney 2005, arXiv:astro-ph/0506723
    MOND, "standard": Milgrom 1983, ApJ 270, 371, doi:10.1086/161131, eq. 10;
        reviewed in arXiv:1112.3960
    Pseudo-isothermal halo: Begeman, Broeils & Sanders 1991, MNRAS 249, 523,
        doi:10.1093/mnras/249.3.523, eqs. 1-2
    Radial acceleration relation: McGaugh et al. 2016, arXiv:1609.05917
    NFW: Navarro, Frenk & White 1997, arXiv:astro-ph/9611107
    Burkert 1995, arXiv:astro-ph/9504041
    Halo velocity profiles and fits to SPARC: Li et al. 2020, arXiv:2001.10538
    Mass-to-light priors: Li et al. 2018, arXiv:1803.00022

SPARC tabulates Vdisk and Vbul for a stellar mass-to-light ratio of 1 at
3.6 micron, and Vgas includes helium. A negative value marks a net outward
force, so the squared contributions keep the sign: V|V| (arXiv:1606.09251,
eq. 2).
"""
import typing as tp
from itertools import product

import numpy as np
import pandas as pd
from iminuit import Minuit

from pygrc.fit import Fit

G = 4.30091e-6  # kpc (km/s)^2 / Msun
A0 = 1.2e-10  # m/s^2
H0 = 73.0  # km/s/Mpc, as adopted by SPARC
KPC_IN_M = 3.0856775814913673e19
ML_DISK = 0.5
ML_BULGE = 0.7


def acceleration(v_squared, r):
    """Centripetal acceleration in m/s^2 from V^2 in (km/s)^2 and r in kpc."""
    return np.asarray(v_squared) / np.asarray(r) * 1e6 / KPC_IN_M


def v_baryon_squared(
    data: pd.DataFrame, ml_disk: float = ML_DISK, ml_bulge: float = ML_BULGE
) -> np.ndarray:
    """Signed squared Newtonian velocity of gas, disk and bulge at the data radii."""
    gas, disk, bulge = (data[c].to_numpy() for c in ("Vgas", "Vdisk", "Vbul"))
    return (
        gas * np.abs(gas)
        + ml_disk * disk * np.abs(disk)
        + ml_bulge * bulge * np.abs(bulge)
    )


def mond_velocity(r, v2_bar, a0: float = A0, interpolation: str = "simple"):
    """
    Circular velocity in MOND for a given Newtonian baryonic V^2.

    interpolation is "simple", "standard" or "rar". The algebraic relation
    ignores the external field effect.
    """
    g_bar = acceleration(v2_bar, r)
    y = np.maximum(np.abs(g_bar), 1e-30) / a0
    if interpolation == "simple":
        nu = 0.5 + np.sqrt(0.25 + 1 / y)
    elif interpolation == "standard":
        nu = np.sqrt(0.5 + np.sqrt(0.25 + 1 / y**2))
    elif interpolation == "rar":
        nu = -1 / np.expm1(-np.sqrt(y))
    else:
        raise ValueError("interpolation must be 'simple', 'standard' or 'rar'")
    return np.sqrt(np.maximum(nu * v2_bar, 0))


def nfw_halo(r, v200, c):
    """
    NFW halo (Navarro, Frenk & White 1997).

    v200: velocity at R200 in km/s, c: concentration R200/Rs.
    """
    x = np.asarray(r) / (v200 / (10 * H0 * 1e-3))

    def enclosed(y):
        return np.log1p(y) - y / (1 + y)

    return v200 * np.sqrt(enclosed(c * x) / (x * enclosed(c)))


def iso_halo(r, rho0, rc):
    """Pseudo-isothermal halo with central density rho0 and core radius rc."""
    x = np.asarray(r) / rc
    return np.sqrt(4 * np.pi * G * rho0 * rc**2 * (1 - np.arctan(x) / x))


def burkert_halo(r, rho0, r0):
    """Burkert (1995) halo with central density rho0 and core radius r0."""
    x = np.asarray(r) / r0
    mass = (
        np.pi
        * rho0
        * r0**3
        * (np.log1p(x**2) + 2 * np.log1p(x) - 2 * np.arctan(x))
    )
    return np.sqrt(G * mass / r)


def _baryons(data: pd.DataFrame) -> tp.Callable:
    """Interpolated V_bar^2; held at the end values outside the data radii."""
    data = data.sort_values("Rad")
    radius = data["Rad"].to_numpy()
    empty = data.assign(Vgas=0.0, Vdisk=0.0, Vbul=0.0)
    parts = [
        v_baryon_squared(empty.assign(**{column: data[column]}), 1.0, 1.0)
        for column in ("Vgas", "Vdisk", "Vbul")
    ]

    def v2_bar(r, ml_disk, ml_bulge):
        gas, disk, bulge = (np.interp(r, radius, part) for part in parts)
        return gas + ml_disk * disk + ml_bulge * bulge

    return v2_bar


def newtonian(data: pd.DataFrame) -> tp.Callable:
    """Model f(r, ml_disk, ml_bulge): baryons only, Newtonian gravity."""
    v2_bar = _baryons(data)

    def model(r, ml_disk, ml_bulge):
        return np.sqrt(np.maximum(v2_bar(r, ml_disk, ml_bulge), 0))

    return model


def mond(
    data: pd.DataFrame, interpolation: str = "simple", a0: float = A0
) -> tp.Callable:
    """Model f(r, ml_disk, ml_bulge): baryons only, MOND."""
    v2_bar = _baryons(data)

    def model(r, ml_disk, ml_bulge):
        return mond_velocity(r, v2_bar(r, ml_disk, ml_bulge), a0, interpolation)

    return model


def rar(data: pd.DataFrame, a0: float = A0) -> tp.Callable:
    """Model f(r, ml_disk, ml_bulge): radial acceleration relation."""
    return mond(data, "rar", a0)


def _with_halo(data: pd.DataFrame, halo: tp.Callable) -> tp.Callable:
    v2_bar = _baryons(data)

    def velocity(r, ml_disk, ml_bulge, p1, p2):
        return np.sqrt(
            np.maximum(v2_bar(r, ml_disk, ml_bulge) + halo(r, p1, p2) ** 2, 0)
        )

    return velocity


def nfw(data: pd.DataFrame) -> tp.Callable:
    """Model f(r, ml_disk, ml_bulge, v200, c): baryons plus NFW halo."""
    velocity = _with_halo(data, nfw_halo)

    def model(r, ml_disk, ml_bulge, v200, c):
        return velocity(r, ml_disk, ml_bulge, v200, c)

    return model


def iso(data: pd.DataFrame) -> tp.Callable:
    """Model f(r, ml_disk, ml_bulge, rho0, rc): baryons plus isothermal halo."""
    velocity = _with_halo(data, iso_halo)

    def model(r, ml_disk, ml_bulge, rho0, rc):
        return velocity(r, ml_disk, ml_bulge, rho0, rc)

    return model


def burkert(data: pd.DataFrame) -> tp.Callable:
    """Model f(r, ml_disk, ml_bulge, rho0, r0): baryons plus Burkert halo."""
    velocity = _with_halo(data, burkert_halo)

    def model(r, ml_disk, ml_bulge, rho0, r0):
        return velocity(r, ml_disk, ml_bulge, rho0, r0)

    return model


_NFW_LIMITS = ((10, 500), (0.1, 1000))
_NFW_STARTS = ((50.0, 120.0, 250.0), (2.0, 10.0, 40.0))
_CORE_LIMITS = ((1e3, 1e10), (0.05, 100))
_CORE_STARTS = ((1e6, 3e7, 5e8), (0.5, 3.0, 15.0))

# name: (factory, halo parameter limits, halo starting values)
MODELS: dict = {
    "newtonian": (newtonian, (), ()),
    "mond": (mond, (), ()),
    "rar": (rar, (), ()),
    "nfw": (nfw, _NFW_LIMITS, _NFW_STARTS),
    "iso": (iso, _CORE_LIMITS, _CORE_STARTS),
    "burkert": (burkert, _CORE_LIMITS, _CORE_STARTS),
}

def fit_galaxy(
    data: pd.DataFrame, model: str = "rar", priors: bool = True
) -> tp.Tuple[Minuit, tp.Callable]:
    """
    Fit one of the built-in models to a galaxy.

    Args:
        data: SPARC table as returned by Reader.read
        model: "newtonian", "mond", "rar", "nfw", "iso" or "burkert"
        priors: apply Gaussian priors of 25% width on the mass-to-light ratios,
            centred on 0.5 (disk) and 0.7 (bulge)

    Returns:
        (iminuit object, model function)

    Halo fits start from a grid of initial values and keep the lowest
    chi-square. ml_bulge is fixed for galaxies without a bulge. The errors include only
    errV: distance and inclination uncertainties are not propagated.
    """
    if model not in MODELS:
        raise ValueError(f"model must be one of {', '.join(MODELS)}")
    factory, halo_limits, halo_starts = MODELS[model]
    function = factory(data)
    has_bulge = bool(data["Vbul"].any())

    constraints = {}
    if priors:
        constraints["ml_disk"] = (ML_DISK, 0.25 * ML_DISK)
        if has_bulge:
            constraints["ml_bulge"] = (ML_BULGE, 0.25 * ML_BULGE)

    trials = []
    for halo_init in product(*halo_starts):
        fitter = Fit(data["Rad"], data["Vobs"], ML_DISK, ML_BULGE, *halo_init)
        trials.append(
            fitter.fit_lsq(
                function,
                [(0.01, 5), (0.01, 5), *halo_limits],
                data["errV"],
                [False, not has_bulge] + [False] * len(halo_limits),
                priors=constraints,
                minos=False,
            )
        )
    m = min(trials, key=lambda t: t.fval if np.isfinite(t.fval) else np.inf)
    if m.valid:
        m.minos()
    return m, function
